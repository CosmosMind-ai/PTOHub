import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""Fixed contiguous split-KV merge microbenchmark.

Run one static shape per process:
    MLA_T=24 MLA_SPLITS=4 python kernel_cap.py

The reference is a standalone PyTorch NPU merge, not a production trace.
Inputs model normalized BF16 partials [T, 64, S, 512] and natural-log
FP32 LSE [T, 64, S]. Empty splits have (-inf, 0); all-empty rows are
outside the contract. The output storage is contiguous [T, 64 * 512].
"""

import math
import os

import torch
import torch_npu
import pypto

import cap_bench_lib


TOKENS = int(os.environ.get("MLA_T", "24"))
SPLITS = int(os.environ.get("MLA_SPLITS", "4"))
HEADS = 64
WIDTH = 512

if TOKENS not in (24, 96) or SPLITS not in (2, 4, 8):
    raise ValueError("MLA_T must be 24 or 96; MLA_SPLITS must be 2, 4, or 8")

ROWS = TOKENS * HEADS
PROJECTION_WIDTH = HEADS * WIDTH
TOL = math.nextafter(0.02, 0.0)


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def merge_p(
    partial: pypto.Tensor((ROWS, SPLITS, WIDTH), pypto.DT_BF16),
    lse: pypto.Tensor((ROWS, SPLITS), pypto.DT_FP32),
    out_rows: pypto.Tensor((ROWS, WIDTH), pypto.DT_BF16),
):
    pypto.set_vec_tile_shapes(32, SPLITS)
    weights = pypto.softmax(lse, -1)

    pypto.set_vec_tile_shapes(2, SPLITS, 128)
    weight_cols = pypto.reshape(weights, [ROWS, SPLITS, 1])
    weighted = pypto.mul(pypto.cast(partial, pypto.DT_FP32), weight_cols)
    merged = pypto.sum(weighted, 1, False)

    pypto.set_vec_tile_shapes(2, 128)
    out_rows[:] = pypto.cast(merged, pypto.DT_BF16)


def _make_sample(generator, with_empty_splits):
    partial = torch.randn(
        (TOKENS, HEADS, SPLITS, WIDTH), generator=generator, dtype=torch.float32
    ).to(torch.bfloat16)
    lse = 4.0 * torch.randn(
        (TOKENS, HEADS, SPLITS), generator=generator, dtype=torch.float32
    )

    if with_empty_splits:
        lse.add_(96.0)
        empty = torch.rand((TOKENS, HEADS, SPLITS), generator=generator) < 0.35
        empty[..., 0] = False
        empty.view(ROWS, SPLITS)[::17, 1:] = True
        lse.masked_fill_(empty, float("-inf"))
        partial.masked_fill_(empty.unsqueeze(-1), 0)

    return partial.npu(), lse.npu()


def build():
    torch.npu.set_device(0)
    generator = torch.Generator(device="cpu").manual_seed(0)
    partial, lse = _make_sample(generator, with_empty_splits=False)
    partial_masked, lse_masked = _make_sample(generator, with_empty_splits=True)

    partial_rows = partial.view(ROWS, SPLITS, WIDTH)
    lse_rows = lse.view(ROWS, SPLITS)
    out_projection = torch.empty(
        (TOKENS, PROJECTION_WIDTH), dtype=torch.bfloat16, device="npu:0"
    )
    out_rows = out_projection.view(ROWS, WIDTH)

    def pto_fn():
        merge_p(partial_rows, lse_rows, out_rows)

    def cann_fn():
        row_max = lse_rows.amax(dim=1, keepdim=True)
        numerators = (lse_rows - row_max).exp()
        weights = numerators / numerators.sum(dim=1, keepdim=True)
        merged = (partial_rows.float() * weights.unsqueeze(-1)).sum(dim=1)
        return merged.to(torch.bfloat16).view(TOKENS, PROJECTION_WIDTH)

    def check_fn():
        with torch.no_grad():
            pto_fn()
            ref = cann_fn()
            dense_error = (out_projection.float() - ref.float()).abs().amax()

            merge_p(
                partial_masked.view(ROWS, SPLITS, WIDTH),
                lse_masked.view(ROWS, SPLITS),
                out_rows,
            )
            masked_lse_rows = lse_masked.view(ROWS, SPLITS)
            weights = torch.softmax(masked_lse_rows, dim=1)
            masked_ref = (
                (partial_masked.view(ROWS, SPLITS, WIDTH).float()
                 * weights.unsqueeze(-1))
                .sum(dim=1)
                .to(torch.bfloat16)
                .view(TOKENS, PROJECTION_WIDTH)
            )
            masked_error = (
                (out_projection.float() - masked_ref.float()).abs().amax()
            )
            maxdiff = torch.maximum(dense_error, masked_error).item()

        return maxdiff if math.isfinite(maxdiff) else float("inf")

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    print(
        f"MLA_MERGE_MICROBENCH T={TOKENS} H={HEADS} S={SPLITS} "
        "baseline=torch_npu_reference production_trace=0",
        flush=True,
    )
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=TOL)
