import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""sg_mla_lse_neutral_tail: standalone synthetic NPU diagnostic.

SG_MLA_T: 6, 24, or 96. SG_MLA_S: 8 or 16.
SG_MLA_D: synthetic partial-O dimension, default 64.
SG_MLA_KEEP: static upper bound on valid splits, default S-4.
Set SG_MLA_KEEP=S to test a fixture that reaches all S splits.

pto_fn is the harness slot name, not a PyPTO implementation.
Neither timed closure calls a production serving backend.
"""

import os

import torch
import torch_npu

import cap_bench_lib


T = int(os.environ.get("SG_MLA_T", "24"))
S = int(os.environ.get("SG_MLA_S", "16"))
D = int(os.environ.get("SG_MLA_D", "64"))
KEEP = int(os.environ.get("SG_MLA_KEEP", str(S - 4)))
HEADS = 64
ROWS = T * HEADS
TOL = 0.02
NEG_INF = float("-inf")

if T not in (6, 24, 96) or S not in (8, 16):
    raise SystemExit("SG_MLA_T must be 6/24/96; SG_MLA_S must be 8/16")
if D <= 0 or not 1 <= KEEP <= S:
    raise SystemExit("require SG_MLA_D > 0 and 1 <= SG_MLA_KEEP <= S")


def build():
    torch.npu.set_device(0)
    device = torch.device("npu:0")
    generator = torch.Generator(device="cpu").manual_seed(0)

    token_valid = torch.arange(T, dtype=torch.int32) % (KEEP + 1)
    token_valid[0] = 0
    token_valid[1] = max(1, KEEP - 1)
    token_valid[-1] = KEEP

    row_valid = token_valid.repeat_interleave(HEADS).reshape(ROWS, 1)
    split_ids_cpu = torch.arange(S, dtype=torch.int32).reshape(1, S)
    valid_cpu = split_ids_cpu < row_valid
    lse_cpu = torch.randn(ROWS, S, generator=generator).mul_(4.0)
    partial_cpu = torch.randn(
        ROWS, S, D, generator=generator, dtype=torch.float32
    ).to(torch.bfloat16)
    lse_cpu.masked_fill_(~valid_cpu, float("nan"))
    partial_cpu.masked_fill_(~valid_cpu.unsqueeze(-1), float("nan"))

    lse = lse_cpu.to(device)
    partial = partial_cpu.to(device)
    split_ids = split_ids_cpu.to(device)
    mixed_count = row_valid.to(device)
    count = mixed_count.clone()

    lse_prefix = lse.narrow(1, 0, KEEP)
    partial_prefix = partial.narrow(1, 0, KEEP)
    split_prefix = split_ids.narrow(1, 0, KEEP)

    out_pto = torch.empty((ROWS, D), dtype=torch.bfloat16, device=device)
    out_ref = torch.empty_like(out_pto)
    lse_pto = torch.empty((ROWS, 1), dtype=torch.float32, device=device)
    lse_ref = torch.empty_like(lse_pto)

    def pto_fn():
        """Static-prefix approximation; count must never exceed KEEP."""
        valid = split_prefix < count
        empty = count == 0
        logits = lse_prefix.masked_fill(~valid, NEG_INF)
        row_max = logits.amax(dim=1, keepdim=True).masked_fill(empty, 0.0)
        weights = (logits - row_max).exp()
        denom = weights.sum(dim=1, keepdim=True).masked_fill(empty, 1.0)

        values = partial_prefix.masked_fill(~valid.unsqueeze(-1), 0.0).float()
        weighted = torch.bmm(weights.unsqueeze(1), values).squeeze(1)
        out_pto.copy_(weighted / denom)
        lse_pto.copy_((row_max + denom.log()).masked_fill(empty, NEG_INF))

    def cann_fn():
        """Full-width synthetic baseline; not the production CANN chain."""
        valid = split_ids < count
        empty = count == 0
        logits = lse.masked_fill(~valid, NEG_INF)
        safe_logits = logits.masked_fill(empty, 0.0)
        weights = torch.softmax(safe_logits, dim=1).masked_fill(~valid, 0.0)
        values = partial.masked_fill(~valid.unsqueeze(-1), 0.0).float()

        out_ref.copy_((weights.unsqueeze(-1) * values).sum(dim=1))
        lse_ref.copy_(
            torch.logsumexp(safe_logits, dim=1, keepdim=True)
            .masked_fill(empty, NEG_INF)
        )

    def max_abs_error(actual, expected):
        matched_neg_inf = torch.isneginf(actual) & torch.isneginf(expected)
        actual = actual.float().masked_fill(matched_neg_inf, 0.0)
        expected = expected.float().masked_fill(matched_neg_inf, 0.0)
        error = (actual - expected).abs()
        return error.masked_fill(~torch.isfinite(error), float("inf")).amax().item()

    def check_fn():
        count.copy_(mixed_count)
        pto_fn()
        cann_fn()
        maxdiff = max(
            max_abs_error(out_pto, out_ref),
            max_abs_error(lse_pto, lse_ref),
        )

        try:
            count.zero_()
            pto_fn()
            cann_fn()
            empty_ok = (
                (out_pto == 0).all()
                & (out_ref == 0).all()
                & torch.isneginf(lse_pto).all()
                & torch.isneginf(lse_ref).all()
            ).item()
            return maxdiff if empty_ok else float("inf")
        finally:
            count.copy_(mixed_count)

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    print("SYNTHETIC_DIAGNOSTIC_ONLY: torch_npu vs torch_npu; not a PTO result")
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=TOL)
