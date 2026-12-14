import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""Self-contained MLA split-KV merge capture benchmark.

Run with MLA_SPLITKV_T=6 or 24 and MLA_SPLITKV_P=8 or 16.
The reference is a synthetic NPU baseline, not a production binding.

Inputs are materialized, normalized BF16 partial contexts, finite FP32
natural-log LSEs, and FP32 validity bits in {0, 1}. Invalid slots must
also contain initialized finite values. An all-empty row returns zero.
"""

import math
import os

import torch
import torch_npu
import pypto

import cap_bench_lib


TOKENS = int(os.environ.get("MLA_SPLITKV_T", "24"))
SPLITS = int(os.environ.get("MLA_SPLITKV_P", "16"))
HEADS = 64
WIDTH = 512
ROWS = TOKENS * HEADS
LSE_FLOOR = -3.4028234663852886e38
TOL = math.nextafter(0.02, 0.0)

if TOKENS not in (6, 24) or SPLITS not in (8, 16):
    raise ValueError("Supported static variants: T=6/24, P=8/16.")


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def pto_merge(
    partial: pypto.Tensor((ROWS, SPLITS, WIDTH), pypto.DT_BF16),
    lse: pypto.Tensor((ROWS, SPLITS), pypto.DT_FP32),
    valid: pypto.Tensor((ROWS, SPLITS), pypto.DT_FP32),
    output: pypto.Tensor((ROWS, 1, WIDTH), pypto.DT_BF16),
):
    pypto.set_vec_tile_shapes(16, SPLITS)
    invalid = pypto.sub(pypto.mul(valid, -1.0), -1.0)
    masked_lse = pypto.add(
        pypto.mul(lse, valid), pypto.mul(invalid, LSE_FLOOR)
    )
    row_max = pypto.amax(masked_lse, -1, True)
    numer = pypto.mul(pypto.exp(pypto.sub(masked_lse, row_max)), valid)
    mass = pypto.sum(numer, -1, True)
    live = pypto.amax(valid, -1, True)
    empty = pypto.sub(pypto.mul(live, -1.0), -1.0)
    weight = pypto.div(numer, pypto.add(mass, empty))

    pypto.set_vec_tile_shapes(1, SPLITS, 128)
    weight_col = pypto.reshape(weight, [ROWS, SPLITS, 1])
    weighted = pypto.mul(pypto.cast(partial, pypto.DT_FP32), weight_col)
    merged = pypto.sum(weighted, 1, True)
    output[:] = pypto.cast(merged, pypto.DT_BF16)


def build():
    torch.npu.set_device(0)
    device = torch.device("npu:0")
    generator = torch.Generator(device="cpu").manual_seed(0)

    partial = torch.randn(
        (ROWS, SPLITS, WIDTH), dtype=torch.float32, generator=generator
    ).to(device=device, dtype=torch.bfloat16)
    base_lse = torch.randn(
        (ROWS, SPLITS), dtype=torch.float32, generator=generator
    ) * 4.0

    row_ids = torch.arange(ROWS).view(ROWS, 1)
    split_ids = torch.arange(SPLITS).view(1, SPLITS)
    base_live = split_ids < (1 + row_ids.remainder(SPLITS))
    mixed_live = (
        (row_ids.remainder(5) != 0)
        & ((row_ids + split_ids).remainder(3) != 0)
    )

    near_max = 10000.0 - 0.25 * split_ids.float()
    wide_gap = torch.where(split_ids.remainder(2) == 0, 10000.0, -10000.0)
    extreme_lse = torch.where(
        row_ids.remainder(3) == 0,
        near_max,
        torch.where(row_ids.remainder(3) == 1, wide_gap, -10000.0),
    )

    cases = {
        "benchmark": (base_lse, base_live),
        "all_empty": (base_lse, torch.zeros_like(base_live)),
        "mixed_empty": (base_lse, mixed_live),
        "single_live": (base_lse, split_ids == row_ids.remainder(SPLITS)),
        "extreme_lse": (extreme_lse, mixed_live),
        "equal_lse": (torch.full_like(base_lse, -10000.0), base_live),
    }

    lse = torch.empty((ROWS, SPLITS), device=device, dtype=torch.float32)
    valid = torch.empty_like(lse)
    pto_out = torch.empty((ROWS, 1, WIDTH), device=device, dtype=torch.bfloat16)
    cann_out = torch.empty_like(pto_out)

    def load_case(name):
        host_lse, host_live = cases[name]
        lse.copy_(host_lse.masked_fill(~host_live, 20000.0))
        valid.copy_(host_live.to(dtype=torch.float32))

    def pto_fn():
        pto_merge(partial, lse, valid, pto_out)

    def cann_fn():
        invalid = valid.eq(0)
        safe_logits = lse.masked_fill(invalid, float("-inf"))
        safe_logits = safe_logits.masked_fill(
            invalid.all(dim=-1, keepdim=True), 0.0
        )
        weight = torch.softmax(safe_logits, dim=-1).masked_fill(invalid, 0.0)
        merged = (partial.float() * weight.unsqueeze(-1)).sum(dim=1, keepdim=True)
        cann_out.copy_(merged)

    def check_fn():
        worst = 0.0
        try:
            for name in cases:
                load_case(name)
                pto_out.fill_(float("nan"))
                cann_out.fill_(float("nan"))
                pto_fn()
                cann_fn()

                got = pto_out.float()
                ref = cann_out.float()
                empty = valid.eq(0).all(dim=-1).view(ROWS, 1, 1)

                if not (torch.isfinite(got) & torch.isfinite(ref)).all().item():
                    return math.inf
                if (((got != 0) | (ref != 0)) & empty).any().item():
                    return math.inf

                row_error = (got - ref).abs().amax(dim=-1)
                row_scale = ref.abs().amax(dim=-1).clamp_min(1e-6)
                worst = max(worst, (row_error / row_scale).max().item())
        finally:
            load_case("benchmark")
        return worst

    load_case("benchmark")
    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=TOL)
