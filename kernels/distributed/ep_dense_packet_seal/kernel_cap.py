import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""ep_dense_packet_seal：FULL_DECODE_ONLY，EP=8 / T=96。

输入是已按目的 rank 排好的 BF16 bucket 和设备端 INT32 有效行数。
每个 rank 的有效槽是前缀，槽号不变，不重排、不压缩、不改变发送量。
激活必须有限；无效槽可以残留任意有限值，本核仍将其发包字段清零。

可运行的对拍 ABI：rank-major INT8 payload、FP32 行 scale、INT8
有效标志（每槽一字节，0/1），三平面共 23,616,000 字节。有效零行
的 payload 和 scale 都为零，但标志仍为 1。

题面没有提供生产 CANN 入口、发包描述符或 padding 规则。这里的
cann_fn 是同契约的 CANN 算子链，不冒充原生产链。立项前须核对上述
ABI（包括有效位是否位打包），并将 cann_fn 接到真实发包准备入口；
只接受 capturable=1、生产 CANN replay >= 40 us 且 PTO 更快的结果。
"""

import math

import torch
import torch_npu
import pypto

import cap_bench_lib


EP = 8
T = 96
TOPK = 6
SLOTS = T * TOPK
ROWS = EP * SLOTS
HIDDEN = 5120
DENOM_FLOOR = 2.0 ** -110


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def seal_p(
    activation: pypto.Tensor((ROWS, HIDDEN), pypto.DT_BF16),
    counts: pypto.Tensor((EP,), pypto.DT_INT32),
    prefix_table: pypto.Tensor((SLOTS + 1, SLOTS), pypto.DT_INT8),
    payload_out: pypto.Tensor((ROWS, HIDDEN), pypto.DT_INT8),
    scale_out: pypto.Tensor((ROWS, 1), pypto.DT_FP32),
    valid_out: pypto.Tensor((ROWS, 1), pypto.DT_INT8),
):
    pypto.set_vec_tile_shapes(1, 5120)

    valid_rank = pypto.index_select(prefix_table, 0, counts)
    valid = pypto.reshape(valid_rank, [ROWS, 1])
    valid_fp16 = pypto.cast(valid, pypto.DT_FP16)
    valid_fp32 = pypto.cast(valid_fp16, pypto.DT_FP32)

    activation_fp32 = pypto.cast(activation, pypto.DT_FP32)
    peak = pypto.reshape(
        pypto.amax(pypto.abs(activation_fp32), -1), [ROWS, 1]
    )
    delta = pypto.sub(peak, DENOM_FLOOR)
    denom = pypto.add(
        peak, pypto.mul(pypto.sub(pypto.abs(delta), delta), 0.5)
    )
    scale_mul = pypto.mul(
        pypto.mul(pypto.reciprocal(denom), 127.0), valid_fp32
    )

    payload_out[:] = pypto.quantize(
        activation_fp32, scale_mul, pypto.DT_INT8, axis=-1
    )
    scale_out[:] = pypto.mul(pypto.div(peak, 127.0), valid_fp32)
    valid_out[:] = valid


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)
    device = torch.device("npu:0")

    activation = torch.randn(
        (EP, SLOTS, HIDDEN), device=device, dtype=torch.bfloat16
    ).view(ROWS, HIDDEN)
    count_cases = torch.tensor(
        [[576, 0, 1, 575, 17, 32, 287, 64],
         [0, 576, 0, 1, 18, 31, 288, 63]],
        device=device,
        dtype=torch.int32,
    )
    counts = count_cases[0].clone()

    slot_ids = torch.arange(SLOTS, dtype=torch.int32)
    row_limits = torch.arange(SLOTS + 1, dtype=torch.int32)
    prefix_table = (
        (slot_ids[None, :] < row_limits[:, None]).to(torch.int8).to(device)
    )

    def allocate_packet():
        return (
            torch.empty(
                (EP, SLOTS, HIDDEN), device=device, dtype=torch.int8
            ).view(ROWS, HIDDEN),
            torch.empty(
                (EP, SLOTS, 1), device=device, dtype=torch.float32
            ).view(ROWS, 1),
            torch.empty(
                (EP, SLOTS, 1), device=device, dtype=torch.int8
            ).view(ROWS, 1),
        )

    payload_pto, scale_pto, valid_pto = allocate_packet()
    payload_ref, scale_ref, valid_ref = allocate_packet()
    valid_ref_rank = valid_ref.view(EP, SLOTS)

    def pto_fn():
        seal_p(
            activation, counts, prefix_table, payload_pto, scale_pto, valid_pto
        )

    def cann_fn():
        torch.index_select(prefix_table, 0, counts, out=valid_ref_rank)
        valid_fp32 = valid_ref.float()
        activation_fp32 = activation.float()
        peak = activation_fp32.abs().amax(dim=-1, keepdim=True)
        scale_mul = peak.clamp_min(DENOM_FLOOR).reciprocal_()
        scale_mul.mul_(127.0).mul_(valid_fp32)
        torch.div(peak, 127.0, out=scale_ref)
        scale_ref.mul_(valid_fp32)
        activation_fp32.mul_(scale_mul).round_()
        payload_ref.copy_(activation_fp32)

    def check_fn():
        """标志和无效槽必须精确；有效 payload 最多差一个量化级。"""
        slot_ids_device = slot_ids.to(device)
        worst = 0.0
        activation[0].zero_()
        activation[SLOTS].zero_()

        try:
            for case in count_cases:
                counts.copy_(case)
                pto_fn()
                cann_fn()

                expected = (
                    slot_ids_device[None, :] < counts[:, None]
                ).reshape(ROWS, 1)
                expected_byte = expected.to(torch.int8)
                wrong_valid = (
                    (valid_pto != expected_byte).any()
                    | (valid_ref != expected_byte).any()
                )
                wrong_padding = (
                    ((payload_pto != 0) & ~expected).any()
                    | ((payload_ref != 0) & ~expected).any()
                    | ((scale_pto != 0) & ~expected).any()
                    | ((scale_ref != 0) & ~expected).any()
                )
                if (wrong_valid | wrong_padding).item():
                    return float("inf")

                payload_diff = (
                    payload_pto.float() - payload_ref.float()
                ).abs().amax()
                scale_diff = (
                    (scale_pto - scale_ref).abs()
                    / (1e-8 + 2e-6 * scale_ref.abs())
                ).amax()
                error = torch.maximum(payload_diff, scale_diff).item()
                if not math.isfinite(error):
                    return float("inf")
                worst = max(worst, error)
        finally:
            counts.copy_(count_cases[0])

        return worst

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=1.0)
