import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""CANN-only capture smoke test; never eligible for PyPTO admission."""

import math
import os
import sys

import torch
import torch_npu

import cap_bench_lib


TOL = math.nextafter(0.02, 0.0)


def build():
    rows = int(os.environ.get("PROMPT_ROWS", "192"))
    vocab = int(os.environ.get("PROMPT_VOCAB", "129280"))
    if rows not in (24, 96, 192) or vocab < 8:
        raise ValueError("PROMPT_ROWS must be 24, 96, or 192; PROMPT_VOCAB must be >= 8")

    torch.npu.set_device(0)
    torch.manual_seed(0)
    logits = torch.randn((rows, vocab), dtype=torch.float32).npu()

    logits[0].fill_(-1000.0)
    logits[0, 0] = 1000.0
    logits[0, vocab - 1] = 1000.0
    logits[1].fill_(1000.0)

    smoke_out = None
    cann_out = None

    def pto_fn():
        """Harness candidate slot; intentionally executes CANN, not PyPTO."""
        nonlocal smoke_out
        smoke_out = torch.log_softmax(logits, dim=-1)

    def cann_fn():
        nonlocal cann_out
        cann_out = torch.log_softmax(logits, dim=-1)

    def check_fn():
        pto_fn()
        cann_fn()

        smoke_ids = torch.topk(smoke_out, k=8, dim=-1, sorted=True).indices
        cann_ids = torch.topk(cann_out, k=8, dim=-1, sorted=True).indices
        token_ids = torch.tensor(
            [0, vocab - 1], device=logits.device, dtype=torch.long
        ).expand(rows, 2)
        smoke_selected = torch.gather(smoke_out, -1, token_ids)
        cann_selected = torch.gather(cann_out, -1, token_ids)
        ordered_match = (smoke_ids == cann_ids).all()
        selected_match = (smoke_selected == cann_selected).all()

        errors = []
        for start in range(0, rows, 8):
            block = logits[start : start + 8]
            shifted = block - block.amax(dim=-1, keepdim=True)
            expected = shifted - shifted.exp().sum(dim=-1, keepdim=True).log()
            actual = smoke_out[start : start + 8]
            baseline = cann_out[start : start + 8]
            pair_error = (actual - baseline).abs() / baseline.abs().clamp_min(1.0)
            math_error = (actual - expected).abs() / expected.abs().clamp_min(1.0)
            errors.append(torch.maximum(pair_error.amax(), math_error.amax()))

        maxdiff = torch.stack(errors).amax()
        if not (ordered_match & selected_match & torch.isfinite(maxdiff)).item():
            return math.inf
        return maxdiff.item()

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    print("SMOKE_ONLY: both timed paths are CANN; not an admission result", file=sys.stderr)
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=TOL)
