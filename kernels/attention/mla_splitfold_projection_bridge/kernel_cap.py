import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""Self-contained capture smoke bench for MLA splitfold projection input.

Run one static bucket per process:
    MLA_T=6 MLA_SPLITS=4 python kernel_cap.py

The input ABI is contiguous BF16 partial [T*64*S, 512] in [T,H,S,D]
order and contiguous FP32 LSE [T*64, S]. A masked split already has
LSE=MASK_LSE and an exactly zero partial. This encoding is an input
contract, not work performed inside the captured graph.
"""

import os
import sys

import torch
import torch_npu
import pypto

import cap_bench_lib


HEADS = 64
VALUE_WIDTH = 512
MASK_LSE = -1.0e20
TOL = 0.02


def make_bridge(rows, splits):
    split_rows = rows * splits

    @pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
    def bridge(
        partial: pypto.Tensor((split_rows, VALUE_WIDTH), pypto.DT_BF16),
        lse: pypto.Tensor((rows, splits), pypto.DT_FP32),
        projection_rows: pypto.Tensor((rows, VALUE_WIDTH), pypto.DT_BF16),
    ):
        pypto.set_vec_tile_shapes(16, splits)
        weights = pypto.softmax(lse, -1)

        pypto.set_vec_tile_shapes(8, 128)
        weighted = pypto.mul(
            pypto.cast(partial, pypto.DT_FP32),
            pypto.reshape(weights, (split_rows, 1)),
        )

        pypto.set_vec_tile_shapes(2, splits, 128)
        merged = pypto.sum(
            pypto.reshape(weighted, (rows, splits, VALUE_WIDTH)), 1
        )

        pypto.set_vec_tile_shapes(8, 128)
        projection_rows[:] = pypto.cast(
            pypto.reshape(merged, (rows, VALUE_WIDTH)), pypto.DT_BF16
        )

    return bridge


def make_case(name, rows, splits):
    """Return host inputs, the mask, and an independent BF16 oracle."""
    generator = torch.Generator(device="cpu").manual_seed(2026)
    payload = torch.randn(
        (rows, splits, VALUE_WIDTH), generator=generator, dtype=torch.float32
    ).to(torch.bfloat16)
    logits = torch.randn(
        (rows, splits), generator=generator, dtype=torch.float32
    ) * 4.0

    row_ids = torch.arange(rows).view(rows, 1)
    split_ids = torch.arange(splits).view(1, splits)
    logits = logits + ((row_ids % 7).float() - 3.0) * 64.0

    if name == "all_live":
        masked = torch.zeros((rows, splits), dtype=torch.bool)
    elif name == "one_live":
        masked = split_ids != row_ids % splits
    elif name == "mixed_empty":
        masked = ((row_ids + split_ids) % 3 == 0) | (row_ids % 11 == 0)
    elif name == "all_empty":
        masked = torch.ones((rows, splits), dtype=torch.bool)
    else:
        raise ValueError(f"unknown case: {name}")

    payload.masked_fill_(masked.unsqueeze(-1), 0)
    all_empty = masked.all(dim=1)
    scores = logits.double().masked_fill(masked, float("-inf"))
    scores[all_empty] = 0.0
    weights = torch.softmax(scores, dim=-1).masked_fill(masked, 0.0)
    expected = (weights.unsqueeze(-1) * payload.double()).sum(dim=1)
    lse = logits.masked_fill(masked, MASK_LSE)
    return payload.view(rows * splits, VALUE_WIDTH), lse, all_empty, expected.bfloat16()


def max_row_diff(actual, expected):
    """Worst row-wise relative L-inf error, not per-element relative error."""
    actual = actual.float()
    expected = expected.float()
    if not torch.isfinite(actual).all().item():
        return float("inf")
    error = (actual - expected).abs().amax(dim=1)
    scale = expected.abs().amax(dim=1).clamp_min(1.0e-6)
    return (error / scale).max().item()


def build():
    tokens = int(os.environ.get("MLA_T", "6"))
    splits = int(os.environ.get("MLA_SPLITS", "4"))
    if tokens not in (6, 24) or splits not in (4, 8):
        raise ValueError("supported buckets: MLA_T={6,24}, MLA_SPLITS={4,8}")

    device_index = int(os.environ.get("MLA_DEVICE", "0"))
    torch.npu.set_device(device_index)
    device = torch.device(f"npu:{device_index}")
    rows = tokens * HEADS
    projection_shape = (tokens, HEADS * VALUE_WIDTH)
    bridge = make_bridge(rows, splits)

    partial = torch.empty(
        (rows * splits, VALUE_WIDTH), dtype=torch.bfloat16, device=device
    )
    lse = torch.empty((rows, splits), dtype=torch.float32, device=device)
    projection_out = torch.empty(projection_shape, dtype=torch.bfloat16, device=device)
    projection_rows = projection_out.view(rows, VALUE_WIDTH)
    partial_by_split = partial.view(rows, splits, VALUE_WIDTH)

    def load_case(name):
        host_partial, host_lse, all_empty, expected = make_case(name, rows, splits)
        partial.copy_(host_partial)
        lse.copy_(host_lse)
        return all_empty, expected

    def pto_fn():
        bridge(partial, lse, projection_rows)

    def cann_fn():
        """Synthetic NPU baseline; the final cast writes projection layout."""
        weights = torch.softmax(lse, dim=-1)
        merged = (partial_by_split.float() * weights.unsqueeze(-1)).sum(dim=1)
        return merged.view(projection_shape).to(torch.bfloat16)

    def check_fn():
        worst = 0.0
        try:
            for name in ("all_live", "one_live", "mixed_empty", "all_empty"):
                all_empty, expected = load_case(name)
                projection_out.fill_(float("nan"))
                pto_fn()
                reference = cann_fn()
                actual = projection_rows.cpu()
                reference = reference.view(rows, VALUE_WIDTH).cpu()

                if (
                    (actual[all_empty] != 0).any().item()
                    or (reference[all_empty] != 0).any().item()
                ):
                    return float("inf")

                worst = max(
                    worst,
                    max_row_diff(actual, reference),
                    max_row_diff(actual, expected),
                    max_row_diff(reference, expected),
                )
        finally:
            load_case("all_live")
        return worst

    load_case("all_live")
    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    print(
        "MLA_SPLITFOLD: synthetic capture baseline; not a production retention result",
        file=sys.stderr,
        flush=True,
    )
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=TOL)
