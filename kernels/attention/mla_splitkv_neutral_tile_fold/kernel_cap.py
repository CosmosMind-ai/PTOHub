import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""Self-contained capture benchmark for a dense MLA split-KV output merge.

Set CAP_T to 6/12/24/48/96/192 and CAP_SPLIT to 4/8 before launch.
Each process compiles and measures one static bucket on NPU 0.

Inputs are already materialized. No paged KV or production decode glue
is involved. The reference times a standalone torch_npu operator chain,
not a verified production MLA merge.

The PTO arithmetic mask requires binary FP32 validity, finite partials
and LSEs in every slot, and valid LSEs greater than -1e20. Empty rows
produce zero. This kernel does not return merged LSE.
"""

import math
import os

import torch
import torch_npu
import pypto

import cap_bench_lib


TOKENS = int(os.environ.get("CAP_T", "192"))
SPLITS = int(os.environ.get("CAP_SPLIT", "8"))
HEADS = 64
VALUE_WIDTH = 512
ROWS = TOKENS * HEADS
MASK_FLOOR = -1.0e30
TOL = math.nextafter(0.02, 0.0)

if TOKENS not in (6, 12, 24, 48, 96, 192):
    raise ValueError("CAP_T must be one of 6, 12, 24, 48, 96, 192")
if SPLITS not in (4, 8):
    raise ValueError("CAP_SPLIT must be 4 or 8")


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def mla_splitkv_lse_fold(
    partial: pypto.Tensor((ROWS * SPLITS, VALUE_WIDTH), pypto.DT_BF16),
    split_lse: pypto.Tensor((ROWS, SPLITS), pypto.DT_FP32),
    valid: pypto.Tensor((ROWS, SPLITS), pypto.DT_FP32),
    output: pypto.Tensor((ROWS, VALUE_WIDTH), pypto.DT_BF16),
):
    pypto.set_vec_tile_shapes(16, SPLITS)
    ones = pypto.full((ROWS, SPLITS), 1.0, pypto.DT_FP32)
    invalid = pypto.sub(ones, valid)
    masked_lse = pypto.add(
        pypto.mul(split_lse, valid),
        pypto.mul(invalid, MASK_FLOOR),
    )
    weights = pypto.mul(pypto.softmax(masked_lse, -1), valid)
    row_weights = pypto.reshape(weights, (ROWS * SPLITS, 1))

    pypto.set_vec_tile_shapes(16, 128)
    weighted = pypto.mul(pypto.cast(partial, pypto.DT_FP32), row_weights)

    pypto.set_vec_tile_shapes(4, SPLITS, 128)
    split_values = pypto.reshape(weighted, (ROWS, SPLITS, VALUE_WIDTH))
    folded = pypto.sum(split_values, 1)

    pypto.set_vec_tile_shapes(16, 128)
    output[:] = pypto.cast(
        pypto.reshape(folded, (ROWS, VALUE_WIDTH)), pypto.DT_BF16
    )


def build():
    torch.npu.set_device(0)
    rng = torch.Generator(device="cpu").manual_seed(0)

    valid_host = torch.rand((ROWS, SPLITS), generator=rng) > 0.25
    valid_host[:HEADS].zero_()
    valid_host[HEADS : 2 * HEADS].zero_()
    valid_host[HEADS : 2 * HEADS, -1] = True

    lse_host = torch.randn((ROWS, SPLITS), generator=rng) * 4.0
    lse_host.masked_fill_(~valid_host, 80.0)
    partial = torch.randn(
        (ROWS * SPLITS, VALUE_WIDTH), generator=rng, dtype=torch.bfloat16
    ).npu()
    split_lse = lse_host.npu()
    valid = valid_host.float().npu()
    saved_valid = valid.clone()

    ref_partial = partial.view(ROWS, SPLITS, VALUE_WIDTH)
    pto_out = torch.empty((ROWS, VALUE_WIDTH), dtype=torch.bfloat16).npu()
    cann_out = torch.empty_like(pto_out)

    def pto_fn():
        mla_splitkv_lse_fold(partial, split_lse, valid, pto_out)

    def cann_fn():
        invalid = valid.eq(0)
        masked_lse = split_lse.masked_fill(invalid, MASK_FLOOR)
        weights = torch.softmax(masked_lse, dim=-1).masked_fill(invalid, 0.0)
        weighted = ref_partial.float() * weights.unsqueeze(-1)
        cann_out.copy_(weighted.sum(dim=1))

    def compare():
        pto_out.fill_(float("nan"))
        cann_out.fill_(float("nan"))
        pto_fn()
        cann_fn()

        candidate = pto_out.float()
        reference = cann_out.float()
        empty = valid.sum(dim=1) == 0
        exact_empty = (
            (~empty[:, None]) | ((candidate == 0) & (reference == 0))
        ).all()
        finite = torch.isfinite(candidate).all() & torch.isfinite(reference).all()

        row_scale = reference.abs().amax(dim=1).clamp_min(1.0e-6)
        row_error = (candidate - reference).abs().amax(dim=1)
        maxdiff = (row_error / row_scale).max()
        return torch.where(
            exact_empty & finite, maxdiff, torch.full_like(maxdiff, float("inf"))
        ).item()

    def check_fn():
        mixed_diff = compare()
        try:
            valid.zero_()
            empty_diff = compare()
        finally:
            valid.copy_(saved_valid)
            torch.npu.synchronize()
        return max(mixed_diff, empty_diff)

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=TOL)
