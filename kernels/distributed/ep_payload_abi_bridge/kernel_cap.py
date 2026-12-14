import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""EP payload 连续别名微基准：单卡 BF16，静态 top6 路由。

RMSNorm 是可用模板 API 提供的本地 producer 和 consumer，不模拟
MoE 数学或 HCCL 协议。计时前已完成路由打包、视图绑定和张量分配。
"""

import math
import os

import torch
import torch_npu
import pypto

import cap_bench_lib


TOKENS = int(os.environ.get("EP_BUCKET", "96"))
HIDDEN = 5120
TOPK = 6
EXPERTS = 384
ROWS = TOKENS * TOPK
EPS = 1e-6
TOL = 0.02

if TOKENS not in (24, 96):
    raise ValueError("EP_BUCKET 必须为 24 或 96")


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def produce_payload(
    packed: pypto.Tensor((ROWS, HIDDEN), pypto.DT_BF16),
    weight: pypto.Tensor((HIDDEN,), pypto.DT_BF16),
    output: pypto.Tensor((ROWS, HIDDEN), pypto.DT_BF16),
):
    pypto.set_vec_tile_shapes(4, 1280)
    output[:] = pypto.rms_norm(packed, weight, epsilon=EPS)


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)

    token_ids = torch.arange(TOKENS, dtype=torch.int64)
    lane_ids = torch.arange(TOPK, dtype=torch.int64)
    expert_by_slot = (
        token_ids[:, None] * 13 + lane_ids[None, :] * 17
    ).remainder(EXPERTS).view(-1)

    packed_to_slot = torch.argsort(expert_by_slot, stable=True)
    slot_to_packed = torch.argsort(packed_to_slot)
    packed_to_token = packed_to_slot // TOPK
    expert_counts = torch.bincount(expert_by_slot, minlength=EXPERTS)

    route = (
        packed_to_slot.npu(),
        slot_to_packed.npu(),
        expert_counts.npu(),
    )
    route_before = tuple(tensor.clone() for tensor in route)

    def make_fixture():
        token_input = torch.randn(TOKENS, HIDDEN, dtype=torch.bfloat16)
        return token_input.index_select(0, packed_to_token).npu()

    fixture0 = make_fixture()
    fixture1 = make_fixture()
    packed_input = fixture0.clone()

    producer_weight = torch.linspace(0.75, 1.25, HIDDEN).to(torch.bfloat16).npu()
    consumer_weight = torch.linspace(1.25, 0.75, HIDDEN).to(torch.bfloat16).npu()

    payload = torch.zeros_like(packed_input)
    direct_wire = payload.view(-1)
    staged_wire = torch.empty_like(direct_wire)

    direct_packet = (direct_wire.view(ROWS, HIDDEN), route)
    staged_packet = (staged_wire.view(ROWS, HIDDEN), route)

    if (
        not direct_wire.is_contiguous()
        or direct_wire.data_ptr() != payload.data_ptr()
        or direct_wire.dtype != payload.dtype
        or direct_wire.numel() != payload.numel()
        or staged_wire.data_ptr() == direct_wire.data_ptr()
    ):
        raise RuntimeError("payload 连续别名或 staging 缓冲区不符合约定")

    direct_output = None
    staged_output = None

    def consume(packet):
        """本地 CANN reader 只读 payload；路由 sidecar 原样传递。"""
        send_rows, _route = packet
        return torch_npu.npu_rms_norm(send_rows, consumer_weight, epsilon=EPS)[0]

    def pto_fn():
        nonlocal direct_output
        produce_payload(packed_input, producer_weight, payload)
        direct_output = consume(direct_packet)

    def cann_fn():
        nonlocal staged_output
        produce_payload(packed_input, producer_weight, payload)
        staged_wire.copy_(direct_wire)
        staged_output = consume(staged_packet)

    def max_absdiff(actual, expected):
        diff = (actual.float() - expected.float()).abs().max().item()
        return diff if math.isfinite(diff) else math.inf

    def check_fn():
        worst = 0.0
        try:
            for fixture in (fixture0, fixture1):
                packed_input.copy_(fixture)

                pto_fn()
                direct_bits = direct_wire.cpu().view(torch.int16)

                cann_fn()
                staged_bits = staged_wire.cpu().view(torch.int16)
                if not torch.equal(direct_bits, staged_bits):
                    return math.inf

                oracle_payload = torch_npu.npu_rms_norm(
                    packed_input, producer_weight, epsilon=EPS
                )[0]
                worst = max(
                    worst,
                    max_absdiff(payload, oracle_payload),
                    max_absdiff(direct_output, staged_output),
                )

            if direct_packet[1] is not route or staged_packet[1] is not route:
                return math.inf
            if any(
                not torch.equal(actual.cpu(), expected.cpu())
                for actual, expected in zip(route, route_before)
            ):
                return math.inf
            return worst
        finally:
            packed_input.copy_(fixture0)
            torch.npu.synchronize()

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=TOL)
