import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""kernel_cap.py — FULL_DECODE_ONLY 过滤后 logprob，默认筛选 T=24。

CAP_T=6/24/96 在导入时选择静态档位。输入为有限、非负的 FP32 概率；
有效采样行至少保留一个正概率 token，padding 列由已有 keep 掩码排除。
利用 log(0)=-inf，避免对 logprob 再做一次全表 masked_fill。
"""

import os

import torch
import torch_npu
import pypto

import cap_bench_lib


TOKENS = int(os.environ.get("CAP_T", "24"))
if TOKENS not in (6, 24, 96):
    raise ValueError("CAP_T must be 6, 24, or 96")

VOCAB = 129280
WIDTH = 131072
BLOCK = 4096
GROUPS = WIDTH // BLOCK
BLOCK_ROWS = TOKENS * GROUPS
SHAPE = (TOKENS, WIDTH)


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def survivor_normalize(
    prob: pypto.Tensor((TOKENS, WIDTH), pypto.DT_FP32),
    keep_bytes: pypto.Tensor((TOKENS, WIDTH), pypto.DT_UINT8),
    normalized: pypto.Tensor((TOKENS, WIDTH), pypto.DT_FP32),
):
    pypto.set_vec_tile_shapes(1, BLOCK)
    mask_half = pypto.cast(keep_bytes, pypto.DT_FP16)
    mask_float = pypto.cast(mask_half, pypto.DT_FP32)
    retained = pypto.mul(prob, mask_float)
    blocks = pypto.reshape(retained, [BLOCK_ROWS, BLOCK])
    partial = pypto.sum(blocks, -1)
    partial_rows = pypto.reshape(partial, [TOKENS, GROUPS])

    pypto.set_vec_tile_shapes(1, GROUPS)
    mass = pypto.reshape(pypto.sum(partial_rows, -1), [TOKENS, 1])

    pypto.set_vec_tile_shapes(1, BLOCK)
    normalized[:] = pypto.div(retained, mass)


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)
    device = torch.device("npu:0")

    prob = torch.rand(SHAPE, dtype=torch.float32, device=device)
    prob[:, VOCAB:] = 0.0
    prob[:, 0] = 0.0
    prob[:, 1] = 0.5
    prob.div_(prob.sum(dim=-1, keepdim=True))

    keep = torch.rand(SHAPE, device=device) < 0.125
    keep[:, VOCAB:] = False
    keep[:, :2] = True
    keep[0, 2:] = False
    keep[1, :VOCAB] = True

    # bool 与 uint8 同宽；这是已有 0/1 掩码的别名，不是预计算的浮点掩码。
    keep_bytes = keep.view(torch.uint8)
    pto_out = torch.empty_like(prob)
    cann_out = torch.empty_like(prob)
    cann_mass = torch.empty((TOKENS, 1), dtype=torch.float32, device=device)
    zero = torch.zeros((), dtype=torch.float32, device=device)

    def pto_fn():
        survivor_normalize(prob, keep_bytes, pto_out)
        # 不假设 frontend 提供 log；该原地设备算子也在同一 replay 计时区内。
        torch.log(pto_out, out=pto_out)

    def cann_fn():
        torch.where(keep, prob, zero, out=cann_out)
        torch.sum(cann_out, dim=-1, keepdim=True, out=cann_mass)
        torch.div(cann_out, cann_mass, out=cann_out)
        torch.log(cann_out, out=cann_out)

    def check_fn():
        pto_fn()
        cann_fn()
        expect_neg_inf = (~keep) | (prob == 0)
        both_finite = torch.isfinite(pto_out) & torch.isfinite(cann_out)
        valid = torch.where(
            expect_neg_inf,
            torch.isneginf(pto_out) & torch.isneginf(cann_out),
            both_finite,
        )
        finite_diff = torch.where(both_finite, (pto_out - cann_out).abs(), zero)
        maxdiff = torch.where(valid, finite_diff, float("inf")).amax()
        return maxdiff.item()

    return pto_fn, cann_fn, check_fn


def main():
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=2e-5)


if __name__ == "__main__":
    main()
