import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""kernel_cap.py — FULL_DECODE_ONLY / hbg_mla_reduce_to_proj

默认筛选档 T=24、split=16。用 HBG_T=6|24|96、HBG_SPLITS=4|16
在不同进程选择静态图；replay 不读取环境变量。

输入 ABI：split-major 的自然对数 LSE 和已在 split 内归一化的 BF16
partial，另有生产者给出的每 token 有效 split 前缀长度。两个只读中性行
占用表尾，不要求生产者清理失效 partial。输出 ABI 为连续的
[token, head, latent] BF16，直接绑定官方投影输入，不替换或计时投影。
50 us 是默认档的待测整段筛选线，不是实测结果。
"""
import os

import torch
import torch_npu
import pypto

import cap_bench_lib


TOKENS = int(os.environ.get("HBG_T", "24"))
SPLITS = int(os.environ.get("HBG_SPLITS", "16"))
if TOKENS not in (6, 24, 96) or SPLITS not in (4, 16):
    raise ValueError("HBG_T must be 6/24/96 and HBG_SPLITS must be 4/16")

HEADS = 64
LATENT = 512
ROWS = TOKENS * HEADS
LANES = ROWS * SPLITS
TABLE_ROWS = LANES + 2
PROJ_WIDTH = HEADS * LATENT


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def reduce_to_proj(
    lse_table: pypto.Tensor((TABLE_ROWS, 1), pypto.DT_FP32),
    partial_table: pypto.Tensor((TABLE_ROWS, LATENT), pypto.DT_BF16),
    source_ids: pypto.Tensor((LANES,), pypto.DT_INT32),
    proj_input: pypto.Tensor((TOKENS, PROJ_WIDTH), pypto.DT_BF16),
):
    pypto.set_vec_tile_shapes(16, SPLITS)
    packed = pypto.index_select(lse_table, 0, source_ids)
    logits = pypto.reshape(packed, [ROWS, SPLITS])
    weights = pypto.softmax(logits, -1)

    pypto.set_vec_tile_shapes(SPLITS, 256)
    partial = pypto.index_select(partial_table, 0, source_ids)
    weighted = pypto.mul(
        pypto.cast(partial, pypto.DT_FP32),
        pypto.reshape(weights, [LANES, 1]),
    )

    pypto.set_vec_tile_shapes(1, SPLITS, 256)
    grouped = pypto.reshape(weighted, [ROWS, SPLITS, LATENT])
    reduced = pypto.sum(grouped, 1)
    pypto.set_vec_tile_shapes(1, 512)
    proj_input[:] = pypto.cast(
        pypto.reshape(reduced, [TOKENS, PROJ_WIDTH]), pypto.DT_BF16
    )


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)
    device = torch.device("npu:0")
    fp32 = torch.float32
    bf16 = torch.bfloat16
    i32 = torch.int32

    lse = torch.empty((TABLE_ROWS, 1), device=device, dtype=fp32)
    partial = torch.empty((TABLE_ROWS, LATENT), device=device, dtype=bf16)
    lse[:LANES].normal_(0.0, 4.0)
    partial[:LANES].normal_()
    lse[LANES].fill_(float("-inf"))
    lse[LANES + 1].zero_()
    partial[LANES:].zero_()

    counts = torch.randint(
        0, SPLITS + 1, (TOKENS, 1, 1), device=device, dtype=i32
    )
    counts[0].zero_()
    counts[1].fill_(1)
    counts[2].fill_(SPLITS - 1)
    counts[3].fill_(SPLITS)

    split_axis = torch.arange(SPLITS, device=device, dtype=i32).view(1, 1, SPLITS)
    row_axis = torch.arange(ROWS, device=device, dtype=i32).view(TOKENS, HEADS, 1)
    physical = split_axis * ROWS + row_axis
    masked_row = torch.tensor(LANES, device=device, dtype=i32)
    empty_row = torch.tensor(LANES + 1, device=device, dtype=i32)

    out_pto = torch.empty((TOKENS, PROJ_WIDTH), device=device, dtype=bf16)
    out_ref = torch.empty_like(out_pto)
    ids_pto = torch.empty_like(physical)
    ids_ref = torch.empty_like(physical)
    flat_pto = ids_pto.view(LANES)
    flat_ref = ids_ref.view(LANES)

    def bind_rows(dst):
        """图内按当前 counts 绑定；空 token 只读取 (LSE=0, partial=0)。"""
        fallback = torch.where(counts == 0, empty_row, masked_row)
        torch.where(split_axis < counts, physical, fallback, out=dst)

    def pto_fn():
        bind_rows(ids_pto)
        reduce_to_proj(lse, partial, flat_pto, out_pto)

    def cann_fn():
        bind_rows(ids_ref)
        scores = torch.index_select(lse, 0, flat_ref).view(ROWS, 1, SPLITS)
        values = torch.index_select(partial, 0, flat_ref).view(ROWS, SPLITS, LATENT)
        merged = torch.bmm(torch.softmax(scores, dim=-1), values.float())
        out_ref.copy_(merged.view(TOKENS, PROJ_WIDTH))

    def check_fn():
        """独立按物理 split 轴验算，避免两个计时闭包共享错误的行号映射。"""
        pto_fn()
        cann_fn()
        valid = split_axis.view(SPLITS, 1, 1) < counts.view(1, TOKENS, 1)
        scores = lse[:LANES].view(SPLITS, TOKENS, HEADS)
        scores = scores.masked_fill(~valid, float("-inf"))
        scores = scores.masked_fill(counts.view(1, TOKENS, 1) == 0, 0.0)
        weights = torch.softmax(scores, dim=0).masked_fill(~valid, 0.0)
        values = partial[:LANES].view(SPLITS, TOKENS, HEADS, LATENT)
        oracle = (weights.unsqueeze(-1) * values.float()).sum(dim=0)
        oracle = oracle.reshape(TOKENS, PROJ_WIDTH).to(bf16).float()
        got = out_pto.float()
        ref = out_ref.float()
        error = torch.stack((
            (got - ref).abs().amax(),
            (got - oracle).abs().amax(),
            (ref - oracle).abs().amax(),
        )).amax()
        torch.npu.synchronize()
        return error.item()

    return pto_fn, cann_fn, check_fn


def main():
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=0.03125)


if __name__ == "__main__":
    main()
