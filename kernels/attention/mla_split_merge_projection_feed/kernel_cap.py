import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""Standalone MLA split merge -> projection input capture microbenchmark.

Run a separate process per static bucket:
    MLA_CAP_T=24 MLA_CAP_SPLIT=4 python kernel_cap.py

Input: normalized BF16 partials [tokens * heads, splits, width] and
FP32 natural-log LSE [tokens * heads, splits]. An empty split has LSE
-inf and finite payload. Every row must have at least one live split.

Output: contiguous BF16 [tokens, heads * width], in token-major,
head-major order. The row view and projection view share storage.
Width 512 and 64 local heads are fixture parameters, not verified
properties of a production AscendMLAImpl cut.
"""

import os

import torch
import torch_npu
import pypto

import cap_bench_lib


TOKENS = int(os.environ.get("MLA_CAP_T", "24"))
SPLITS = int(os.environ.get("MLA_CAP_SPLIT", "4"))
HEADS = 64
WIDTH = 512
ROWS = TOKENS * HEADS
TOL = 0.02

if TOKENS not in (24, 96) or SPLITS not in (4, 8):
    raise ValueError("Supported buckets: MLA_CAP_T=24/96, MLA_CAP_SPLIT=4/8")


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def split_fold_projection(
    partials: pypto.Tensor((ROWS, SPLITS, WIDTH), pypto.DT_BF16),
    lse: pypto.Tensor((ROWS, SPLITS), pypto.DT_FP32),
    output_rows: pypto.Tensor((ROWS, WIDTH), pypto.DT_BF16),
):
    pypto.set_vec_tile_shapes(8, SPLITS)
    row_max = pypto.amax(lse, -1, keepdim=True)
    exp_shifted = pypto.exp(pypto.sub(lse, row_max))
    denominator = pypto.sum(exp_shifted, -1, keepdim=True)
    weights = pypto.div(exp_shifted, denominator)
    weight_columns = pypto.reshape(weights, (ROWS, SPLITS, 1))

    pypto.set_vec_tile_shapes(4, SPLITS, 128)
    weighted = pypto.mul(pypto.cast(partials, pypto.DT_FP32), weight_columns)
    folded = pypto.sum(weighted, 1, keepdim=False)

    pypto.set_vec_tile_shapes(4, 128)
    output_rows[:] = pypto.cast(folded, pypto.DT_BF16)


def build():
    torch.npu.set_device(0)
    generator = torch.Generator(device="cpu").manual_seed(0)
    partials = torch.randn(
        (ROWS, SPLITS, WIDTH), generator=generator, dtype=torch.float32
    ).to(torch.bfloat16).npu()

    lse_host = 8.0 * torch.randn(
        (ROWS, SPLITS), generator=generator, dtype=torch.float32
    )
    lse_host[::7, 1:] = float("-inf")
    lse_host[1::7, -1] = float("-inf")
    lse = lse_host.npu()

    projection_input = torch.empty(
        (TOKENS, HEADS * WIDTH), dtype=torch.bfloat16, device=partials.device
    )
    output_rows = projection_input.view(ROWS, WIDTH)

    def pto_fn():
        split_fold_projection(partials, lse, output_rows)
        return projection_input

    def cann_fn():
        weights = torch.softmax(lse, dim=-1)
        weighted = partials.float() * weights.unsqueeze(-1)
        folded = weighted.sum(dim=1, dtype=torch.float32)
        return folded.to(torch.bfloat16).view(TOKENS, HEADS * WIDTH)

    @torch.no_grad()
    def check_fn():
        """Max per-token/head relative L-infinity error, outside capture."""
        output_rows.fill_(float("nan"))
        actual = pto_fn()
        expected = cann_fn()
        torch.npu.synchronize()

        actual_rows = actual.float().view(ROWS, WIDTH)
        expected_rows = expected.float().view(ROWS, WIDTH)
        if not (torch.isfinite(actual_rows).all()
                & torch.isfinite(expected_rows).all()).item():
            return float("inf")

        error = (actual_rows - expected_rows).abs().amax(dim=-1)
        scale = expected_rows.abs().amax(dim=-1)
        if ((scale == 0) & (error != 0)).any().item():
            return float("inf")
        safe_scale = torch.where(scale > 0, scale, torch.ones_like(scale))
        return (error / safe_scale).max().item()

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=TOL)
