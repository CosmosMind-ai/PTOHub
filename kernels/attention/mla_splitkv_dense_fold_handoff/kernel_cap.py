import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""MLA split-KV fold 的自包含 NPUGraph smoke benchmark。

输入为连续 BF16 split 内归一化 partial 和 FP32 自然对数 LSE。
只覆盖所有 split 有效、LSE 有限的静态桶，不访问分页 KV，不执行投影。
参考路径使用 Torch NPU 算子检验折叠公式，不代表生产 CANN 基线。
"""

import math
import os

import torch
import torch_npu
import pypto

import cap_bench_lib


HEADS = 64
WIDTH = 512
TOL = 0.02


def make_kernel(tokens, splits):
    rows = tokens * HEADS
    partial_shape = (rows, splits, WIDTH)
    lse_shape = (rows, splits)
    output_shape = (rows, WIDTH)

    @pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
    def fold(
        partial: pypto.Tensor(partial_shape, pypto.DT_BF16),
        lse: pypto.Tensor(lse_shape, pypto.DT_FP32),
        output: pypto.Tensor(output_shape, pypto.DT_BF16),
    ):
        pypto.set_vec_tile_shapes(32, splits)
        weights = pypto.softmax(lse, -1)
        split_weights = pypto.reshape(weights, [rows, splits, 1])

        pypto.set_vec_tile_shapes(1, splits, 256)
        partial_fp32 = pypto.cast(partial, pypto.DT_FP32)
        weighted = pypto.mul(partial_fp32, split_weights)
        folded = pypto.sum(weighted, 1)

        pypto.set_vec_tile_shapes(1, 256)
        output[:] = pypto.cast(
            pypto.reshape(folded, [rows, WIDTH]), pypto.DT_BF16
        )

    return fold


def build():
    tokens = int(os.environ.get("MLA_FOLD_T", "96"))
    splits = int(os.environ.get("MLA_FOLD_S", "8"))
    if tokens not in (6, 24, 96, 192) or splits not in (2, 4, 8):
        raise ValueError("支持 T=6/24/96/192 和 S=2/4/8")

    torch.npu.set_device(0)
    torch.manual_seed(0)

    rows = tokens * HEADS
    partial = torch.randn(
        tokens, HEADS, splits, WIDTH, dtype=torch.bfloat16
    ).npu()
    relative_lse = torch.randn(tokens, HEADS, splits, dtype=torch.float32)
    row_offset = torch.linspace(-128.0, 128.0, rows).view(tokens, HEADS, 1)
    lse = (relative_lse * 3.0 + row_offset).npu()

    pto_out = torch.empty(tokens, HEADS * WIDTH, dtype=torch.bfloat16).npu()
    cann_out = torch.empty_like(pto_out)

    partial_rows = partial.view(rows, splits, WIDTH)
    lse_rows = lse.view(rows, splits)
    pto_rows = pto_out.view(rows, WIDTH)
    cann_rows = cann_out.view(rows, WIDTH)
    fold = make_kernel(tokens, splits)

    def pto_fn():
        fold(partial_rows, lse_rows, pto_rows)

    def cann_fn():
        row_max = lse_rows.amax(dim=1, keepdim=True)
        unnormalized = (lse_rows - row_max).exp()
        denominator = unnormalized.sum(dim=1, keepdim=True)
        numerator = (
            partial_rows.float() * unnormalized.unsqueeze(-1)
        ).sum(dim=1)
        cann_rows.copy_(numerator / denominator)

    def check_fn():
        pto_out.fill_(float("nan"))
        cann_out.fill_(float("nan"))
        pto_fn()
        cann_fn()
        max_error = (pto_out.float() - cann_out.float()).abs().amax()
        torch.npu.synchronize()
        maxdiff = max_error.item()
        return maxdiff if math.isfinite(maxdiff) else float("inf")

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=TOL)
