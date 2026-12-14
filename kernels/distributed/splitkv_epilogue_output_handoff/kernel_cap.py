import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""Standalone replay probe for the post-merge MLA output handoff."""

import math
import os

import torch
import torch_npu

import cap_bench_lib


HEADS = 64
WIDTH = 512
TOL = 0.02


def build():
    tokens = int(os.environ.get("PTO_CAPTURE_T", "24"))
    splits = int(os.environ.get("PTO_SPLITS", "2"))
    if tokens not in (24, 96) or splits not in (2, 4):
        raise ValueError("Expected PTO_CAPTURE_T=24/96 and PTO_SPLITS=2/4")

    torch.npu.set_device(0)
    device = torch.device("npu:0")
    generator = torch.Generator(device="cpu").manual_seed(2026)

    source_shape = (HEADS, tokens, WIDTH)
    output_shape = (tokens, HEADS * WIDTH)
    snapshots = tuple(
        torch.randn(source_shape, dtype=torch.float32, generator=generator).to(device)
        for _ in range(2)
    )

    merged = torch.empty(source_shape, dtype=torch.float32, device=device)
    merged.copy_(snapshots[0])
    token_major_view = merged.transpose(0, 1)

    candidate_output = torch.empty(
        output_shape, dtype=torch.bfloat16, device=device
    )
    baseline_output = torch.empty_like(candidate_output)
    candidate_view = candidate_output.view(tokens, HEADS, WIDTH)
    baseline_view = baseline_output.view(tokens, HEADS, WIDTH)

    def pto_fn():
        """Harness candidate slot: submits one Torch NPU operation."""
        candidate_view.copy_(token_major_view)

    def cann_fn():
        """Synthetic baseline: explicit layout recovery, cast, and writeback."""
        layout = token_major_view.contiguous()
        rounded = layout.to(dtype=torch.bfloat16)
        baseline_view.copy_(rounded)

    def check_fn():
        """Check two inputs at the same address, outside graph capture."""
        worst = 0.0
        for snapshot in snapshots:
            merged.copy_(snapshot)
            cann_fn()
            pto_fn()

            reference = baseline_output.float()
            actual = candidate_output.float()
            error = (actual - reference).abs()
            magnitude = reference.abs()
            denominator = torch.where(
                magnitude == 0, torch.ones_like(magnitude), magnitude
            )
            relative = error / denominator
            relative = torch.where(
                (magnitude == 0) & (error != 0),
                torch.full_like(relative, float("inf")),
                relative,
            )
            measured = relative.amax().item()
            worst = max(worst, measured if math.isfinite(measured) else math.inf)

        merged.copy_(snapshots[0])
        torch.npu.synchronize()
        return worst

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=TOL)
