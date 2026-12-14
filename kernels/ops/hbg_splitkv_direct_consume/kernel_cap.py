import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""hbg_splitkv_direct_consume：FP32 split-KV fold 直写 BF16 投影入口。

默认测 T=96；使用 --tokens 24 测另一张静态图。
pack 输出 ABI：连续 FP32 partial [T*64, 8, 512]、LSE [T*64, 8]。
投影输入 ABI：连续 BF16 [T, 64*512]，不修改投影或其量化前端。

空 split 使用零 partial 和有限 LSE 哨兵；全空行的 partial 全零。
生产接入时，pack、fold、投影输入读取者必须有顺序依赖。
partial/LSE 在 fold 读完前不得覆盖，投影缓冲在消费者读完前不得覆盖。
并发在途的 replay 实例不得共享这些可写缓冲。
"""

import argparse
import math

import torch
import torch_npu
import pypto

import cap_bench_lib


HEADS = 64
HEAD_DIM = 512
SPLITS = 8
PROJ_K = HEADS * HEAD_DIM
ROWS_24 = 24 * HEADS
ROWS_96 = 96 * HEADS
SPLIT_ROWS_24 = ROWS_24 * SPLITS
SPLIT_ROWS_96 = ROWS_96 * SPLITS
EMPTY_LSE = -1.0e30
TOL = 0.015625


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def fold_into_proj_24(
    partial: pypto.Tensor((ROWS_24, SPLITS, HEAD_DIM), pypto.DT_FP32),
    lse: pypto.Tensor((ROWS_24, SPLITS), pypto.DT_FP32),
    proj_dst: pypto.Tensor((ROWS_24, 1, HEAD_DIM), pypto.DT_BF16),
):
    pypto.set_vec_tile_shapes(32, 8)
    weights = pypto.softmax(lse, -1)

    pypto.set_vec_tile_shapes(8, 512)
    weighted = pypto.mul(
        pypto.reshape(partial, (SPLIT_ROWS_24, HEAD_DIM)),
        pypto.reshape(weights, (SPLIT_ROWS_24, 1)),
    )

    pypto.set_vec_tile_shapes(1, 8, 512)
    folded = pypto.sum(
        pypto.reshape(weighted, (ROWS_24, SPLITS, HEAD_DIM)), 1, True
    )

    pypto.set_vec_tile_shapes(1, 1, 512)
    proj_dst[:] = pypto.cast(folded, pypto.DT_BF16)


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def fold_into_proj_96(
    partial: pypto.Tensor((ROWS_96, SPLITS, HEAD_DIM), pypto.DT_FP32),
    lse: pypto.Tensor((ROWS_96, SPLITS), pypto.DT_FP32),
    proj_dst: pypto.Tensor((ROWS_96, 1, HEAD_DIM), pypto.DT_BF16),
):
    pypto.set_vec_tile_shapes(32, 8)
    weights = pypto.softmax(lse, -1)

    pypto.set_vec_tile_shapes(8, 512)
    weighted = pypto.mul(
        pypto.reshape(partial, (SPLIT_ROWS_96, HEAD_DIM)),
        pypto.reshape(weights, (SPLIT_ROWS_96, 1)),
    )

    pypto.set_vec_tile_shapes(1, 8, 512)
    folded = pypto.sum(
        pypto.reshape(weighted, (ROWS_96, SPLITS, HEAD_DIM)), 1, True
    )

    pypto.set_vec_tile_shapes(1, 1, 512)
    proj_dst[:] = pypto.cast(folded, pypto.DT_BF16)


def build(tokens=96):
    """返回固定设备地址上的两路计时闭包和捕获外数值检查闭包。"""
    if tokens == 24:
        fold_into_proj = fold_into_proj_24
    elif tokens == 96:
        fold_into_proj = fold_into_proj_96
    else:
        raise ValueError("tokens must be 24 or 96")

    torch.npu.set_device(0)
    torch.manual_seed(0)
    device = torch.device("npu:0")
    rows = tokens * HEADS

    partial = torch.empty(
        (rows, SPLITS, HEAD_DIM), device=device, dtype=torch.float32
    )
    lse = torch.empty((rows, SPLITS), device=device, dtype=torch.float32)

    proj_pto = torch.empty((tokens, PROJ_K), device=device, dtype=torch.bfloat16)
    proj_dst = proj_pto.view(rows, 1, HEAD_DIM)
    pto_heads = proj_pto.view(rows, HEAD_DIM)

    proj_cann = torch.empty_like(proj_pto)
    staging_cann = torch.empty_like(proj_pto)
    weighted_cann = torch.empty_like(partial)
    fold_cann = torch.empty((rows, HEAD_DIM), device=device, dtype=torch.float32)
    fold_cann_flat = fold_cann.view(tokens, PROJ_K)

    partial.normal_(mean=0.0, std=0.5)
    lse.normal_(mean=0.0, std=3.0)

    partial[0].zero_()
    lse[0].fill_(EMPTY_LSE)

    partial[1, 1:].zero_()
    lse[1, 1:].fill_(EMPTY_LSE)
    partial[1, 0].fill_(0.75)

    split_tail = SPLITS // 2
    partial[2::7, split_tail:].zero_()
    lse[2::7, split_tail:].fill_(EMPTY_LSE)

    def pto_fn():
        fold_into_proj(partial, lse, proj_dst)

    def cann_fn():
        """参照路径：FP32 fold → BF16 暂存 → 持久投影入口。"""
        weights = torch.softmax(lse, dim=-1)
        torch.mul(partial, weights.unsqueeze(-1), out=weighted_cann)
        torch.sum(weighted_cann, dim=1, out=fold_cann)
        staging_cann.copy_(fold_cann_flat)
        proj_cann.copy_(staging_cann)

    def check_fn():
        """捕获外检查投影视图的完整覆盖和同址输入更新。"""
        errors = []
        for expected in (0.75, -0.5):
            partial[1, 0].fill_(expected)
            proj_pto.fill_(float("nan"))
            proj_cann.fill_(float("nan"))

            pto_fn()
            cann_fn()

            errors.append(
                (proj_pto.float() - proj_cann.float()).abs().amax().item()
            )
            errors.append(pto_heads[0].float().abs().amax().item())
            errors.append(
                (pto_heads[1].float() - expected).abs().amax().item()
            )

        return max(errors) if all(math.isfinite(err) for err in errors) else math.inf

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, choices=(24, 96), default=96)
    args = parser.parse_args()

    pto_fn, cann_fn, check_fn = build(args.tokens)
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=TOL)
