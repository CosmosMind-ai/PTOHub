import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""moe_slot_weighted_finalize：FULL_DECODE_ONLY 捕获候选。

默认测 T=192；用 --tokens 24 或 --tokens 96 切换档位。
每个进程只编译一个静态形状。输入已是连续 token-major 布局，
权重已经与槽位对齐；不接管重排、路由、归一化或 GEMM。

数值契约：FP32 乘加，先合入共享专家，再加 residual，最后写 BF16。
50 us 是筛选参考线，不是实测结果；胜负由同档位的捕获 replay 判定。
"""

import argparse
import math

import torch
import torch_npu
import pypto

import cap_bench_lib


TOKENS = 192
SLOTS = 6
HIDDEN = 5120
H_TILE = 640
TOL = 0.015625

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, choices=(24, 96, 192), default=192)
    TOKENS = parser.parse_args().tokens

SLOT_ROWS = TOKENS * SLOTS


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def moe_slot_weighted_finalize(
    slots: pypto.Tensor((TOKENS, SLOTS, HIDDEN), pypto.DT_BF16),
    weights: pypto.Tensor((TOKENS, SLOTS), pypto.DT_FP32),
    shared: pypto.Tensor((TOKENS, HIDDEN), pypto.DT_BF16),
    residual: pypto.Tensor((TOKENS, HIDDEN), pypto.DT_BF16),
    output: pypto.Tensor((TOKENS, HIDDEN), pypto.DT_BF16),
):
    """以 2D 行广播加权，再以整组 6 槽为一块沿 slot 轴归约。

    两段 tile 一一对应，不转置，不在组件边界暴露加权中间张量。
    最大 tile 为 6×640，按 6 个 FP32 buffer 估算为 90 KiB；
    中间值是否溢出到 GM 由编译器实际 lowering 决定。
    """
    pypto.set_vec_tile_shapes(SLOTS, H_TILE)
    slot_rows = pypto.reshape(slots, [SLOT_ROWS, HIDDEN])
    weight_rows = pypto.reshape(weights, [SLOT_ROWS, 1])
    weighted = pypto.mul(pypto.cast(slot_rows, pypto.DT_FP32), weight_rows)

    pypto.set_vec_tile_shapes(1, SLOTS, H_TILE)
    weighted_slots = pypto.reshape(weighted, [TOKENS, SLOTS, HIDDEN])
    routed = pypto.sum(weighted_slots, 1, True)

    pypto.set_vec_tile_shapes(1, H_TILE)
    routed_rows = pypto.reshape(routed, [TOKENS, HIDDEN])
    merged = pypto.add(routed_rows, pypto.cast(shared, pypto.DT_FP32))
    finalized = pypto.add(merged, pypto.cast(residual, pypto.DT_FP32))
    output[:] = pypto.cast(finalized, pypto.DT_BF16)


def build():
    torch.npu.set_device(0)
    generator = torch.Generator(device="cpu").manual_seed(0)

    def make_bf16_input(shape):
        return (
            torch.rand(shape, generator=generator)
            .mul_(2.0)
            .sub_(1.0)
            .to(torch.bfloat16)
            .npu()
        )

    slots = make_bf16_input((TOKENS, SLOTS, HIDDEN))
    shared = make_bf16_input((TOKENS, HIDDEN))
    residual = make_bf16_input((TOKENS, HIDDEN))

    host_weights = torch.rand((TOKENS, SLOTS), generator=generator)
    host_weights.div_(host_weights.sum(dim=1, keepdim=True))
    host_weights[0].zero_()
    host_weights[0, 0] = 1.0
    host_weights[1].zero_()
    host_weights[1, -1] = 1.0
    weights = host_weights.npu()

    out_pto = torch.empty_like(residual)
    out_cann = torch.empty_like(residual)

    def pto_fn():
        moe_slot_weighted_finalize(slots, weights, shared, residual, out_pto)

    def cann_fn():
        weighted = torch.mul(slots.float(), weights.unsqueeze(-1))
        routed = torch.sum(weighted, dim=1)
        merged = torch.add(routed, shared.float())
        finalized = torch.add(merged, residual.float())
        out_cann.copy_(finalized)

    def check_fn():
        out_pto.fill_(float("nan"))
        out_cann.fill_(float("nan"))
        pto_fn()
        cann_fn()
        maxdiff = (out_pto.float() - out_cann.float()).abs().amax().item()
        return maxdiff if math.isfinite(maxdiff) else float("inf")

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=TOL)
