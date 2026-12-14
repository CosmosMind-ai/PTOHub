import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""连续槽块的通信缓冲绑定夹具，静态形状 (96 * 6, 5120)。"""

import contextlib
import os
import sys

import torch
import torch.distributed as dist
import torch_npu
import pypto

import cap_bench_lib


T, TOPK, H = 96, 6, 5120
ROWS = T * TOPK
SHAPE = (ROWS, H)
EPS = 1e-6
PAIR_TOL = 0.02
REF_TOL = 0.04


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def slot_norm(
    source: pypto.Tensor((ROWS, H), pypto.DT_BF16),
    weight: pypto.Tensor((H,), pypto.DT_BF16),
    destination: pypto.Tensor((ROWS, H), pypto.DT_BF16),
):
    pypto.set_vec_tile_shapes(4, 1280)
    destination[:] = pypto.rms_norm(source, weight, epsilon=EPS)


def build():
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size not in (1, 2):
        raise ValueError("This fixture supports one local NPU or two HCCL ranks")

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.npu.set_device(local_rank)
    device = torch.device(f"npu:{local_rank}")
    use_hccl = world_size == 2
    if use_hccl and not dist.is_initialized():
        dist.init_process_group(backend="hccl")

    rank = dist.get_rank() if use_hccl else 0
    rows_per_peer = ROWS // world_size

    def buffer():
        return torch.empty(SHAPE, dtype=torch.bfloat16, device=device)

    packed = buffer()
    pto_send, pto_recv, pto_out = buffer(), buffer(), buffer()
    cann_send, cann_recv, cann_out = buffer(), buffer(), buffer()
    staged_send, staged_recv = buffer(), buffer()

    emit_weight = torch.linspace(0.75, 1.25, H).to(
        device=device, dtype=torch.bfloat16
    )
    consume_weight = emit_weight.flip((0,)).contiguous()

    if use_hccl:
        def exchange(send, recv):
            """要求当前栈在非阻塞等待模式下建立消费流依赖并支持图捕获。"""
            work = dist.all_to_all_single(recv, send, async_op=True)
            work.wait()
    else:
        def exchange(send, recv):
            """单卡交换替身，两条路径都执行这次 D2D，不计作 HCCL。"""
            recv.copy_(send, non_blocking=True)

    def pto_fn():
        slot_norm(packed, emit_weight, pto_send)
        exchange(pto_send, pto_recv)
        slot_norm(pto_recv, consume_weight, pto_out)

    def cann_fn():
        slot_norm(packed, emit_weight, staged_send)
        cann_send.copy_(staged_send, non_blocking=True)
        exchange(cann_send, cann_recv)
        staged_recv.copy_(cann_recv, non_blocking=True)
        slot_norm(staged_recv, consume_weight, cann_out)

    def host_slots(peer, case):
        generator = torch.Generator(device="cpu")
        generator.manual_seed(713 + case * world_size + peer)
        values = torch.rand(SHAPE, generator=generator)
        return (values * 2.0 - 1.0).to(torch.bfloat16)

    def check_fn():
        errors = torch.zeros(3, dtype=torch.float32, device=device)
        start = rank * rows_per_peer
        stop = start + rows_per_peer

        for case in range(2):
            sources = [host_slots(peer, case) for peer in range(world_size)]
            packed.copy_(sources[rank])
            pto_out.fill_(-64.0)
            cann_out.fill_(64.0)
            pto_fn()
            cann_fn()

            routed = torch.cat(
                [source[start:stop] for source in sources], dim=0
            ).to(device)
            produced = torch_npu.npu_rms_norm(
                routed, emit_weight, epsilon=EPS
            )[0]
            expected = torch_npu.npu_rms_norm(
                produced, consume_weight, epsilon=EPS
            )[0].float()

            pto_float = pto_out.float()
            cann_float = cann_out.float()
            case_errors = torch.stack((
                (pto_float - cann_float).abs().amax(),
                (pto_float - expected).abs().amax(),
                (cann_float - expected).abs().amax(),
            ))
            case_errors = torch.where(
                torch.isfinite(case_errors),
                case_errors,
                torch.full_like(case_errors, float("inf")),
            )
            errors = torch.maximum(errors, case_errors)

        if use_hccl:
            dist.all_reduce(errors, op=dist.ReduceOp.MAX)

        pair_diff, pto_ref_diff, cann_ref_diff = errors.cpu().tolist()
        if max(pto_ref_diff, cann_ref_diff) > REF_TOL:
            return float("inf")
        return pair_diff

    return pto_fn, cann_fn, check_fn


def main():
    try:
        pto_fn, cann_fn, check_fn = build()
        maxdiff = check_fn()

        if not dist.is_initialized():
            print("local D2D surrogate only; HCCL not tested", file=sys.stderr)
            cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=PAIR_TOL)
        elif dist.get_rank() == 0:
            cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=PAIR_TOL)
        else:
            with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink):
                cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=PAIR_TOL)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
