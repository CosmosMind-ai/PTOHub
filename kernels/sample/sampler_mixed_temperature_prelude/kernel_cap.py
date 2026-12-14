import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""Sampler prelude replay diagnostic; not a PyPTO production candidate.

No arguments or external fixture are required. Optional environment:
    CAP_T=6|24|96|192       default: 192
    CAP_V=<shard width>    default: 32768 (synthetic, not deployment-derived)
    CAP_COPY=0|1           default: 0; enable only to model a separate copy
    CAP_DTYPE=bf16|fp16    default: bf16

Example:
    CAP_T=24 CAP_V=32000 CAP_COPY=0 python kernel_cap.py
"""

import os

import torch
import torch_npu

import cap_bench_lib


TOL = 0.02
CAPTURE_SIZES = (6, 24, 96, 192)
MASK_VALUE = float("-inf")


def _config():
    rows = int(os.environ.get("CAP_T", "192"))
    vocab = int(os.environ.get("CAP_V", "32768"))
    copy_flag = os.environ.get("CAP_COPY", "0")
    dtype_name = os.environ.get("CAP_DTYPE", "bf16")
    dtypes = {"bf16": torch.bfloat16, "fp16": torch.float16}

    if rows not in CAPTURE_SIZES:
        raise ValueError("CAP_T must be one of 6, 24, 96, 192")
    if vocab < 2:
        raise ValueError("CAP_V must be at least 2")
    if copy_flag not in ("0", "1"):
        raise ValueError("CAP_COPY must be 0 or 1")
    if dtype_name not in dtypes:
        raise ValueError("CAP_DTYPE must be bf16 or fp16")
    return rows, vocab, copy_flag == "1", dtypes[dtype_name]


def _maxdiff(actual, reference):
    """CPU-only check; finite relative error plus nonfinite class matching."""
    finite = torch.isfinite(reference)
    if not torch.equal(finite, torch.isfinite(actual)):
        return float("inf")
    if not torch.equal(torch.isnan(actual), torch.isnan(reference)):
        return float("inf")
    if not torch.equal(torch.isneginf(actual), torch.isneginf(reference)):
        return float("inf")
    if not torch.equal(torch.isposinf(actual), torch.isposinf(reference)):
        return float("inf")
    if not finite.any():
        return 0.0

    actual_finite = actual[finite]
    reference_finite = reference[finite]
    relative = (
        (actual_finite - reference_finite).abs()
        / reference_finite.abs().clamp_min(1e-6)
    )
    return relative.max().item()


def _checked_tokens(raw_logits, scaled, invalid, random_rows, noise):
    """Synthetic fixed-stream check, outside capture; not the serving sampler."""
    valid = ~invalid[:, 0]
    random_valid = valid & random_rows
    greedy_valid = valid & ~random_rows

    tokens = torch.full((scaled.shape[0],), -1, dtype=torch.int64)
    tokens[greedy_valid] = raw_logits[greedy_valid].float().argmax(dim=1)
    probabilities = torch.softmax(scaled[random_valid], dim=1)
    tokens[random_valid] = (probabilities / noise[random_valid]).argmax(dim=1)
    return tokens[valid]


def build():
    rows, vocab, has_copy, dtype = _config()
    torch.npu.set_device(0)
    device = torch.device("npu:0")

    logits = torch.empty((rows, vocab), dtype=dtype, device=device)
    temperature = torch.empty((rows, 1), dtype=torch.float32, device=device)
    invalid = torch.empty((rows, 1), dtype=torch.bool, device=device)
    candidate_out = torch.empty((rows, vocab), dtype=torch.float32, device=device)
    reference_out = torch.empty_like(candidate_out) if has_copy else None

    generator = torch.Generator(device="cpu").manual_seed(0)
    source = torch.randn((rows, vocab), generator=generator).to(dtype)
    row_ids = torch.arange(rows)
    random_rows = row_ids.remainder(2).eq(1)
    denominators = torch.where(
        random_rows,
        torch.linspace(0.5, 1.75, rows, dtype=torch.float32),
        torch.ones(rows, dtype=torch.float32),
    ).reshape(rows, 1)
    no_padding = torch.zeros((rows, 1), dtype=torch.bool)
    tail_padding = (row_ids >= rows - 2).reshape(rows, 1)
    split_padding = ((row_ids == 1) | (row_ids == rows - 2)).reshape(rows, 1)
    noise = torch.empty((rows, vocab), dtype=torch.float32).exponential_(
        generator=generator
    ).clamp_min_(torch.finfo(torch.float32).tiny)

    temperature.copy_(denominators)

    def prepare(padding):
        raw = source.clone()
        raw[1, :] = -12.0
        raw[1, 0] = 1.0
        raw[1, 1] = 1.0 + torch.finfo(dtype).eps
        raw[padding[:, 0], 0] = float("nan")
        raw[padding[:, 0], 1] = float("inf")
        logits.copy_(raw)
        invalid.copy_(padding)
        return raw

    def pto_fn():
        """Harness slot for the Torch NPU diagnostic path."""
        torch.div(logits, temperature, out=candidate_out)
        candidate_out.masked_fill_(invalid, MASK_VALUE)

    def cann_fn():
        widened = logits.float()
        scaled = torch.div(widened, temperature)
        masked = scaled.masked_fill(invalid, MASK_VALUE)
        if reference_out is not None:
            reference_out.copy_(masked)
            return reference_out
        return masked

    def check_fn():
        worst = 0.0
        try:
            for padding in (no_padding, tail_padding, split_padding):
                raw = prepare(padding)
                reference = cann_fn().detach().cpu()
                pto_fn()
                actual = candidate_out.detach().cpu()

                worst = max(worst, _maxdiff(actual, reference))
                ref_tokens = _checked_tokens(
                    raw, reference, padding, random_rows, noise
                )
                actual_tokens = _checked_tokens(
                    raw, actual, padding, random_rows, noise
                )
                if not torch.equal(actual_tokens, ref_tokens):
                    return float("inf")

            return worst if worst < TOL else float("inf")
        finally:
            prepare(tail_padding)
            torch.npu.synchronize()

    prepare(tail_padding)
    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    print("TORCH_NPU_DIAGNOSTIC_ONLY: synthetic inputs, not a PyPTO candidate")
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=TOL)
