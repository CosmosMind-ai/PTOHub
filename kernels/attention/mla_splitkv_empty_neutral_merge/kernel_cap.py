import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""Standalone split-KV merge smoke bench; not a production admission result.

Run: python kernel_cap.py
Shape override: MLA_TOKENS=96 MLA_SPLITS=8 python kernel_cap.py

ABI: contiguous BF16 partial [T, 64, S, 512], FP32 LSE [T, 64, S],
and BF16 output [T, 64, 512]. Valid partials are already normalized.
An empty split has LSE -inf and may carry NaN payloads. An all-empty
row writes exact zero. No merged LSE is returned.
"""

import os

import torch
import torch_npu
import pypto

import cap_bench_lib


TOKENS = int(os.environ.get("MLA_TOKENS", "24"))
SPLITS = int(os.environ.get("MLA_SPLITS", "4"))
HEADS = 64
WIDTH = 512
ROWS = TOKENS * HEADS
SPLIT_ROWS = ROWS * SPLITS
NEG_INF = float("-inf")
TOL = 0.02

if not 24 <= TOKENS <= 96 or SPLITS not in (4, 8):
    raise ValueError("Require 24 <= MLA_TOKENS <= 96 and MLA_SPLITS in {4, 8}")


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def merge_pto(
    partial: pypto.Tensor((SPLIT_ROWS, WIDTH), pypto.DT_BF16),
    lse: pypto.Tensor((ROWS, SPLITS), pypto.DT_FP32),
    output: pypto.Tensor((ROWS, WIDTH), pypto.DT_BF16),
):
    pypto.set_vec_tile_shapes(32, SPLITS)
    zero_lse = pypto.full([ROWS, SPLITS], 0.0, pypto.DT_FP32)
    live = lse != NEG_INF
    row_max = pypto.amax(lse, -1, True)
    safe_lse = pypto.where(row_max != NEG_INF, lse, zero_lse)
    probability = pypto.softmax(safe_lse, -1)
    weight = pypto.where(live, probability, zero_lse)

    pypto.set_vec_tile_shapes(4, WIDTH)
    flat_lse = pypto.reshape(lse, [SPLIT_ROWS, 1])
    flat_weight = pypto.reshape(weight, [SPLIT_ROWS, 1])
    value = pypto.cast(partial, pypto.DT_FP32)
    zero_value = pypto.full([SPLIT_ROWS, WIDTH], 0.0, pypto.DT_FP32)
    safe_value = pypto.where(flat_lse != NEG_INF, value, zero_value)
    weighted = pypto.mul(safe_value, flat_weight)

    pypto.set_vec_tile_shapes(1, SPLITS, 256)
    merged = pypto.sum(pypto.reshape(weighted, [ROWS, SPLITS, WIDTH]), 1)

    pypto.set_vec_tile_shapes(4, WIDTH)
    output[:] = pypto.cast(merged, pypto.DT_BF16)


def build():
    torch.npu.set_device(0)
    generator = torch.Generator(device="cpu").manual_seed(0)

    row_id = torch.arange(ROWS).view(ROWS, 1)
    split_id = torch.arange(SPLITS).view(1, SPLITS)
    live_count = (row_id // 2) % (SPLITS + 1)
    live_cpu = ((split_id + row_id // (2 * (SPLITS + 1))) % SPLITS) < live_count
    empty_rows = live_count.squeeze(1) == 0
    singleton_rows = live_count.squeeze(1) == 1

    lse_cpu = torch.randn(ROWS, SPLITS, generator=generator) * 4.0
    lse_cpu += (row_id % 2).float() * 2000.0 - 1000.0
    lse_cpu.masked_fill_(~live_cpu, NEG_INF)

    partial_cpu = torch.randn(
        ROWS, SPLITS, WIDTH, dtype=torch.bfloat16, generator=generator
    )
    partial_cpu.masked_fill_(~live_cpu.unsqueeze(-1), float("nan"))
    singleton_expected = partial_cpu[singleton_rows][live_cpu[singleton_rows]]

    partial = partial_cpu.npu()
    lse = lse_cpu.npu()
    output = torch.empty(ROWS, WIDTH, dtype=torch.bfloat16, device=lse.device)
    partial_flat = partial.view(SPLIT_ROWS, WIDTH)

    def pto_fn():
        merge_pto(partial_flat, lse, output)

    def cann_fn():
        live = lse != NEG_INF
        safe_value = torch.where(live.unsqueeze(-1), partial.float(), 0.0)

        row_max = lse.amax(dim=-1, keepdim=True)
        safe_lse = torch.where(row_max != NEG_INF, lse, 0.0)
        probability = torch.softmax(safe_lse, dim=-1)
        weight = torch.where(live, probability, 0.0)

        return (safe_value * weight.unsqueeze(-1)).sum(dim=1).to(output.dtype)

    def check_fn():
        """Max row-relative L-infinity error; empty rows must be exactly zero."""
        pto_fn()
        reference = cann_fn().cpu()
        actual = output.cpu()

        if not torch.isfinite(actual).all().item():
            return float("inf")
        if not torch.isfinite(reference).all().item():
            return float("inf")
        if torch.count_nonzero(actual[empty_rows]).item():
            return float("inf")
        if torch.count_nonzero(reference[empty_rows]).item():
            return float("inf")
        if not torch.equal(actual[singleton_rows], singleton_expected):
            return float("inf")
        if not torch.equal(reference[singleton_rows], singleton_expected):
            return float("inf")

        actual = actual[~empty_rows].float()
        reference = reference[~empty_rows].float()
        error = (actual - reference).abs().amax(dim=-1)
        scale = reference.abs().amax(dim=-1).clamp_min(1e-6)
        return (error / scale).max().item()

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    print(
        f"SMOKE_ONLY production_eligible=0 T={TOKENS} H={HEADS} S={SPLITS}",
        flush=True,
    )
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=TOL)
