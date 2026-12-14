import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""rope_coeff_shared_cast: 单兼容组、40 层的系数准备 replay 微基准。

输入为连续 FP32 [2*T, 64]：前 T 行是 sin，后 T 行是 cos。
PTO 每次调用转换一次，40 层共享同一对 BF16 [T, 1, 64] 视图。
CANN 每层转换到独立的持久缓冲区，使用上一版同样的跨 dtype copy_。

不接管位置查表，不跨步缓存。仅当位置、行顺序和 padding、
RoPE 配置、系数布局、目标 dtype 与舍入规则均一致时才允许共享。
生产中须等输入就绪后再转换，并确保所有消费者读完后才覆写输出。
"""

import argparse

import torch
import torch_npu
import pypto

import cap_bench_lib


ROPE_DIM = 64
LAYERS = 40
BUCKETS = (6, 24, 96, 192)


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def cast_rows_6(
    rows: pypto.Tensor((12, 64), pypto.DT_FP32),
    out: pypto.Tensor((12, 64), pypto.DT_BF16),
):
    pypto.set_vec_tile_shapes(6, 64)
    out[:] = pypto.cast(rows, pypto.DT_BF16)


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def cast_rows_24(
    rows: pypto.Tensor((48, 64), pypto.DT_FP32),
    out: pypto.Tensor((48, 64), pypto.DT_BF16),
):
    pypto.set_vec_tile_shapes(6, 64)
    out[:] = pypto.cast(rows, pypto.DT_BF16)


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def cast_rows_96(
    rows: pypto.Tensor((192, 64), pypto.DT_FP32),
    out: pypto.Tensor((192, 64), pypto.DT_BF16),
):
    pypto.set_vec_tile_shapes(6, 64)
    out[:] = pypto.cast(rows, pypto.DT_BF16)


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def cast_rows_192(
    rows: pypto.Tensor((384, 64), pypto.DT_FP32),
    out: pypto.Tensor((384, 64), pypto.DT_BF16),
):
    pypto.set_vec_tile_shapes(6, 64)
    out[:] = pypto.cast(rows, pypto.DT_BF16)


def build(tokens=96):
    kernel = {
        6: cast_rows_6,
        24: cast_rows_24,
        96: cast_rows_96,
        192: cast_rows_192,
    }[tokens]
    torch.npu.set_device(0)

    generator = torch.Generator(device="cpu").manual_seed(0)
    phase = torch.randn(
        (tokens, ROPE_DIM), generator=generator, dtype=torch.float32
    )
    first_rows = torch.cat((phase.sin(), phase.cos()), dim=0)
    next_phase = phase + 0.375
    next_rows = torch.cat((next_phase.sin(), next_phase.cos()), dim=0)
    ties = torch.tensor(
        [0.0, -0.0, 0.501953125, -0.501953125, 0.505859375, -0.505859375],
        dtype=torch.float32,
    )
    next_rows[0, :6] = ties
    next_rows[-1, -6:] = ties.flip(0)

    rows = first_rows.npu()
    sin_rows, cos_rows = rows[:tokens], rows[tokens:]
    out_pto = torch.empty_like(rows, dtype=torch.bfloat16)
    out_cann = torch.empty(
        (LAYERS, 2 * tokens, ROPE_DIM),
        device=rows.device,
        dtype=torch.bfloat16,
    )

    destinations = tuple(
        (layer[:tokens], layer[tokens:]) for layer in out_cann.unbind(0)
    )
    cann_views = tuple(
        (sin_dst.unsqueeze(1), cos_dst.unsqueeze(1))
        for sin_dst, cos_dst in destinations
    )
    shared_pair = (
        out_pto[:tokens].unsqueeze(1),
        out_pto[tokens:].unsqueeze(1),
    )
    pto_views = (shared_pair,) * LAYERS

    def pto_fn():
        kernel(rows, out_pto)
        return pto_views

    def cann_fn():
        for sin_dst, cos_dst in destinations:
            sin_dst.copy_(sin_rows, non_blocking=True)
            cos_dst.copy_(cos_rows, non_blocking=True)
        return cann_views

    def check_fn():
        """逐位检查两步的完整输出；不匹配时返回 inf 作为失败标记。"""
        for host_rows in (first_rows, next_rows):
            rows.copy_(host_rows.npu())
            out_pto.fill_(float("nan"))
            out_cann.fill_(float("nan"))
            pto_fn()
            cann_fn()

            expected_bits = host_rows.to(torch.bfloat16).view(torch.int16)
            pto_bits = out_pto.cpu().view(torch.int16)
            cann_bits = out_cann.cpu().view(torch.int16)
            if not torch.equal(pto_bits, expected_bits):
                return float("inf")
            if not torch.equal(
                cann_bits, expected_bits.unsqueeze(0).expand_as(cann_bits)
            ):
                return float("inf")
        return 0.0

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, choices=BUCKETS, default=96)
    args = parser.parse_args()

    pto_fn, cann_fn, check_fn = build(args.tokens)
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=1e-6)
