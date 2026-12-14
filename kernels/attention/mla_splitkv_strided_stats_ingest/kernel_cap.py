import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""MLA split-KV strided-ingest smoke; not a production PTO candidate.

One static shape per process, for example:
    MLA_T=24 MLA_SPLITS=8 MLA_STATS_PITCH=1600 python kernel_cap.py

stats[split, row] is backed by FP32 storage with split stride PITCH.
partial[row, split, channel] is contiguous FP32.
Both paths normalize LSE first, then multiply and sum in split order.
All-empty rows produce zero context when partial values are finite.
"""

import math
import os

import torch
import torch_npu

import cap_bench_lib


TOKENS = int(os.environ.get("MLA_T", "6"))
HEADS = 64
SPLITS = int(os.environ.get("MLA_SPLITS", "4"))
ROWS = TOKENS * HEADS
PITCH = int(os.environ.get("MLA_STATS_PITCH", str(ROWS)))
WIDTH = 512
TOL = 0.02
FP32_MIN = torch.finfo(torch.float32).min


def _fold(stats_by_split, partial_by_split, output):
    """Define one FP32 fold order for both smoke paths."""
    row_max = stats_by_split[0]
    for split in range(1, SPLITS):
        row_max = torch.maximum(row_max, stats_by_split[split])
    row_max = row_max.clamp_min(FP32_MIN)

    denom = torch.exp(stats_by_split[0] - row_max)
    for split in range(1, SPLITS):
        denom = denom + torch.exp(stats_by_split[split] - row_max)
    denom = denom.clamp_min(1.0)

    first_weight = torch.exp(stats_by_split[0] - row_max) / denom
    accumulator = partial_by_split[0] * first_weight.unsqueeze(-1)
    for split in range(1, SPLITS - 1):
        weight = torch.exp(stats_by_split[split] - row_max) / denom
        accumulator = accumulator + partial_by_split[split] * weight.unsqueeze(-1)

    last_weight = torch.exp(stats_by_split[-1] - row_max) / denom
    last_term = partial_by_split[-1] * last_weight.unsqueeze(-1)
    torch.add(accumulator, last_term, out=output)


def build():
    if TOKENS not in (6, 24, 96, 192):
        raise ValueError("MLA_T must be 6, 24, 96, or 192")
    if not 4 <= SPLITS <= 16:
        raise ValueError("MLA_SPLITS must be in [4, 16]")
    if PITCH < ROWS:
        raise ValueError("MLA_STATS_PITCH must be at least T * 64")

    torch.npu.set_device(0)
    torch.manual_seed(0)

    host_stats = torch.full((SPLITS, PITCH), float("nan"), dtype=torch.float32)
    host_stats[:, :ROWS] = 4.0 * torch.randn(SPLITS, ROWS, dtype=torch.float32)
    host_stats[-1, :ROWS:5] = float("-inf")
    host_stats[:, 0] = float("-inf")
    stats = host_stats.npu()
    partial = torch.randn(ROWS, SPLITS, WIDTH, dtype=torch.float32).npu()

    out_direct = torch.empty((ROWS, WIDTH), dtype=torch.float32, device=stats.device)
    out_cann = torch.empty_like(out_direct)

    raw_stats = stats[:, :ROWS]
    direct_columns = tuple(raw_stats.select(0, split) for split in range(SPLITS))
    partial_columns = tuple(partial.select(1, split) for split in range(SPLITS))

    def pto_fn():
        """Direct-ingest smoke lane; no PyPTO compiled kernel."""
        _fold(direct_columns, partial_columns, out_direct)

    def cann_fn():
        packed = raw_stats.transpose(0, 1).contiguous()
        packed_columns = tuple(packed.select(1, split) for split in range(SPLITS))
        _fold(packed_columns, partial_columns, out_cann)

    def check_fn():
        pto_fn()
        cann_fn()

        logits64 = host_stats[:, :ROWS].to(device=stats.device, dtype=torch.float64)
        logits64 = logits64.clamp_min(torch.finfo(torch.float64).min)
        weights64 = torch.softmax(logits64, dim=0)
        weights64[:, 0] = 0.0
        oracle = (
            partial.to(torch.float64) * weights64.transpose(0, 1).unsqueeze(-1)
        ).sum(dim=1)

        denom = oracle.abs().amax().clamp_min(1e-6)
        pair_error = (out_direct - out_cann).abs().amax() / denom
        direct_error = (out_direct - oracle).abs().amax() / denom
        cann_error = (out_cann - oracle).abs().amax() / denom
        maxdiff = torch.maximum(pair_error, torch.maximum(direct_error, cann_error))
        result = maxdiff.item()
        return result if math.isfinite(result) else float("inf")

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    print("SMOKE_ONLY: synthetic inputs, no PTO kernel, not eligible for promotion")
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=TOL)
