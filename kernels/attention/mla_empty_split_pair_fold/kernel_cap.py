import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""mla_empty_split_pair_fold: standalone synthetic merge bench, not a serving hook.

Run one static bucket per process:
    MLA_EPF_T=96 MLA_EPF_SPLIT=2 python kernel_cap.py

ABI:
    partial: BF16 [T*64, S, 512], normalized per-split partials
    lse:     FP32 [T*64, S], natural logarithm
    live:    BOOL [T*64, S]
    out:     BF16 [T, 64, 512], contiguous

Live LSEs are finite and >= -1e30; live partials are finite. Empty payloads
may contain NaNs or infinities. An all-empty row writes exactly zero.
"""

import math
import os

import torch
import torch_npu
import pypto

import cap_bench_lib


TOKENS = int(os.environ.get("MLA_EPF_T", "192"))
SPLITS = int(os.environ.get("MLA_EPF_SPLIT", "4"))
HEADS = 64
WIDTH = 512
ROWS = TOKENS * HEADS
PARTIAL_ROWS = ROWS * SPLITS

LSE_FLOOR = -1.0e30
TOL = math.nextafter(0.02, 0.0)

if TOKENS not in (24, 96, 192) or SPLITS not in (2, 4):
    raise ValueError("MLA_EPF_T must be 24/96/192 and MLA_EPF_SPLIT must be 2/4")


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def mla_splitkv_lse_pack(
    partial: pypto.Tensor((ROWS, SPLITS, WIDTH), pypto.DT_BF16),
    lse: pypto.Tensor((ROWS, SPLITS), pypto.DT_FP32),
    live: pypto.Tensor((ROWS, SPLITS), pypto.DT_BOOL),
    out: pypto.Tensor((TOKENS, HEADS, WIDTH), pypto.DT_BF16),
):
    pypto.set_vec_tile_shapes(128, SPLITS)
    floor = pypto.full([ROWS, SPLITS], LSE_FLOOR, pypto.DT_FP32)
    zeros = pypto.full([ROWS, SPLITS], 0.0, pypto.DT_FP32)
    masked_lse = pypto.where(live, lse, floor)
    row_max = pypto.reshape(pypto.amax(masked_lse, -1), [ROWS, 1])
    numerators = pypto.where(
        live, pypto.exp(pypto.sub(masked_lse, row_max)), zeros
    )
    denom = pypto.reshape(pypto.sum(numerators, -1), [ROWS, 1])
    ones = pypto.full([ROWS, 1], 1.0, pypto.DT_FP32)
    safe_denom = pypto.where(denom > 0.0, denom, ones)
    weights = pypto.div(numerators, safe_denom)

    pypto.set_vec_tile_shapes(8, WIDTH)
    flat_live = pypto.reshape(live, [PARTIAL_ROWS, 1])
    flat_weights = pypto.reshape(weights, [PARTIAL_ROWS, 1])
    values = pypto.cast(
        pypto.reshape(partial, [PARTIAL_ROWS, WIDTH]), pypto.DT_FP32
    )
    zero_values = pypto.full([PARTIAL_ROWS, WIDTH], 0.0, pypto.DT_FP32)
    values = pypto.where(flat_live, values, zero_values)
    weighted = pypto.mul(values, flat_weights)

    pypto.set_vec_tile_shapes(2, SPLITS, WIDTH)
    merged = pypto.sum(pypto.reshape(weighted, [ROWS, SPLITS, WIDTH]), 1)

    pypto.set_vec_tile_shapes(1, 8, WIDTH)
    out[:] = pypto.cast(
        pypto.reshape(merged, [TOKENS, HEADS, WIDTH]), pypto.DT_BF16
    )


def _make_cases():
    rng = torch.Generator().manual_seed(41)
    shape = (ROWS, SPLITS, WIDTH)
    score_shape = (ROWS, SPLITS)

    normal_partial = torch.randn(shape, generator=rng).to(torch.bfloat16)
    normal_lse = torch.randn(score_shape, generator=rng) * 3.0
    normal_live = torch.rand(score_shape, generator=rng) > 0.2

    row_ids = torch.arange(ROWS)
    split_ids = torch.arange(SPLITS)
    pattern_count = 1 << SPLITS
    stress_live = (
        ((row_ids % pattern_count)[:, None] >> split_ids[None, :]) & 1
    ).bool()
    extremes = torch.tensor(
        [
            [1.0e4, -1.0e4],
            [-1.0e4, 1.0e4],
            [1.0e4, 1.0e4],
            [-1.0e4, -1.0e4],
            [1.0e4, 1.0e4 - 0.125],
            [-1.0e4, -1.0e4 + 0.125],
            [LSE_FLOOR, LSE_FLOOR],
        ],
        dtype=torch.float32,
    )
    kinds = (row_ids // pattern_count) % extremes.shape[0]
    stress_lse = extremes[kinds][:, split_ids % 2].contiguous()
    stress_lse.masked_fill_(~stress_live, float("nan"))
    stress_partial = torch.randn(shape, generator=rng).to(torch.bfloat16)
    stress_partial.masked_fill_(~stress_live[..., None], float("nan"))

    return (
        (normal_partial, normal_lse, normal_live),
        (stress_partial, stress_lse, stress_live),
    )


def _oracle(partial, lse, live):
    logits = lse.double().masked_fill(~live, -torch.inf)
    logits = torch.where(live.any(dim=1, keepdim=True), logits, 0.0)
    weights = logits.softmax(dim=1).masked_fill(~live, 0.0)
    values = partial.double().masked_fill(~live[..., None], 0.0)
    return (values * weights[..., None]).sum(dim=1).view(TOKENS, HEADS, WIDTH)


def _maxdiff(actual, expected):
    actual = actual.double()
    expected = expected.double()
    if not torch.isfinite(actual).all() or not torch.isfinite(expected).all():
        return float("inf")
    return ((actual - expected).abs() / expected.abs().clamp_min(1.0)).amax().item()


def build():
    torch.npu.set_device(0)
    device = torch.device("npu:0")
    normal, stress = _make_cases()
    partial, lse, live = (tensor.to(device) for tensor in normal)
    out_shape = (TOKENS, HEADS, WIDTH)
    out_pto = torch.empty(out_shape, device=device, dtype=torch.bfloat16)
    out_ref = torch.empty_like(out_pto)

    def pto_fn():
        mla_splitkv_lse_pack(partial, lse, live, out_pto)

    def cann_fn():
        empty = ~live
        logits = lse.masked_fill(empty, -torch.inf)
        logits = logits.masked_fill(empty.all(dim=1, keepdim=True), 0.0)
        weights = logits.softmax(dim=1).masked_fill(empty, 0.0)
        values = partial.float().masked_fill(empty.unsqueeze(-1), 0.0)
        merged = (values * weights.unsqueeze(-1)).sum(dim=1)
        out_ref.copy_(merged.view(out_shape))

    def load_case(case):
        for destination, source in zip((partial, lse, live), case):
            destination.copy_(source)

    def check_fn():
        worst = 0.0
        try:
            for case in (normal, stress):
                load_case(case)
                out_pto.fill_(float("nan"))
                out_ref.fill_(float("nan"))
                pto_fn()
                cann_fn()
                torch.npu.synchronize()

                actual = out_pto.cpu()
                reference = out_ref.cpu()
                expected = _oracle(*case)
                empty_rows = ~case[2].any(dim=1)
                if (
                    torch.count_nonzero(actual.view(ROWS, WIDTH)[empty_rows]).item()
                    or torch.count_nonzero(reference.view(ROWS, WIDTH)[empty_rows]).item()
                ):
                    return float("inf")

                worst = max(
                    worst,
                    _maxdiff(actual, reference),
                    _maxdiff(actual, expected),
                    _maxdiff(reference, expected),
                )
            return worst
        finally:
            load_case(normal)
            torch.npu.synchronize()

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    if not maxdiff <= TOL:
        raise RuntimeError(f"MLA merge numerical gate failed: maxdiff={maxdiff:.6g}")
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=TOL)
