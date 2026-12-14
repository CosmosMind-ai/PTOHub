import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""Self-contained capture bench for MLA splitKV merge.

Models the fixed-layout output of mla_splitkv_lse_pack, not the pack itself.
The synthetic ABI requires finite FP32 LSE and finite BF16 partials in every
slot, with an explicit FP32 0/1 validity mask. Empty rows produce exact zero.

The NPU reference is a local operator chain, not a production trace.
"""

import math
import os

import torch
import torch_npu
import pypto

import cap_bench_lib


TOKENS = int(os.environ.get("MLA_MERGE_T", "96"))
SPLITS = int(os.environ.get("MLA_MERGE_S", "8"))
HEADS = 64
VALUE_DIM = 512
ROWS = TOKENS * HEADS
LSE_FLOOR = -1.0e30
TOL = 0.02

if TOKENS not in (6, 24, 96) or SPLITS not in (2, 4, 8):
    raise ValueError(f"unsupported capture bucket: T={TOKENS}, S={SPLITS}")


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def mla_merge_p(
    partial: pypto.Tensor((ROWS, SPLITS, VALUE_DIM), pypto.DT_BF16),
    lse: pypto.Tensor((ROWS, SPLITS), pypto.DT_FP32),
    valid: pypto.Tensor((ROWS, SPLITS), pypto.DT_FP32),
    out: pypto.Tensor((ROWS, VALUE_DIM), pypto.DT_BF16),
):
    pypto.set_vec_tile_shapes(16, SPLITS)
    ones = pypto.full([ROWS, SPLITS], 1.0, pypto.DT_FP32)
    masked_lse = pypto.add(
        pypto.mul(lse, valid),
        pypto.mul(pypto.sub(ones, valid), LSE_FLOOR),
    )
    weights = pypto.mul(pypto.softmax(masked_lse, -1), valid)

    pypto.set_vec_tile_shapes(4, SPLITS, 128)
    values = pypto.cast(partial, pypto.DT_FP32)
    weighted = pypto.mul(values, pypto.reshape(weights, [ROWS, SPLITS, 1]))
    merged = pypto.sum(weighted, 1)

    pypto.set_vec_tile_shapes(4, 128)
    out[:] = pypto.cast(pypto.reshape(merged, [ROWS, VALUE_DIM]), pypto.DT_BF16)


def build():
    device_index = int(os.environ.get("MLA_MERGE_DEVICE", "0"))
    torch.npu.set_device(device_index)
    device = torch.device(f"npu:{device_index}")
    rng = torch.Generator(device="cpu").manual_seed(0)

    partial = torch.randn(
        (TOKENS, HEADS, SPLITS, VALUE_DIM), generator=rng, dtype=torch.float32
    ).to(torch.bfloat16).to(device).view(ROWS, SPLITS, VALUE_DIM)
    lse = torch.empty((TOKENS, HEADS, SPLITS), dtype=torch.float32)
    lse.uniform_(-48.0, 48.0, generator=rng)
    lse = lse.to(device).view(ROWS, SPLITS)

    row_ids = torch.arange(ROWS).view(ROWS, 1)
    split_ids = torch.arange(SPLITS).view(1, SPLITS)
    masks = {
        "all_live": torch.ones((ROWS, SPLITS), dtype=torch.bool),
        "single_live": split_ids == row_ids.remainder(SPLITS),
        "mixed": ((row_ids + split_ids).remainder(2) == 0)
        & (row_ids.remainder(7) != 0),
        "all_empty": torch.zeros((ROWS, SPLITS), dtype=torch.bool),
    }
    valid = masks["mixed"].to(device=device, dtype=torch.float32)
    out_pto = torch.empty((ROWS, VALUE_DIM), device=device, dtype=torch.bfloat16)

    def pto_fn():
        mla_merge_p(partial, lse, valid, out_pto)

    def cann_fn():
        masked_lse = lse.masked_fill(valid == 0.0, LSE_FLOOR)
        weights = torch.softmax(masked_lse, dim=-1) * valid
        return (partial.float() * weights.unsqueeze(-1)).sum(dim=1).to(
            torch.bfloat16
        )

    def check_fn():
        """Worst per-row max absolute error divided by the row reference peak."""
        worst = 0.0
        try:
            for mask in masks.values():
                valid.copy_(mask.to(dtype=torch.float32))
                pto_fn()
                ref = cann_fn()
                actual_cpu = out_pto.cpu().float()
                ref_cpu = ref.cpu().float()

                if not (
                    torch.isfinite(actual_cpu).all().item()
                    and torch.isfinite(ref_cpu).all().item()
                ):
                    return math.inf

                live_rows = mask.any(dim=1)
                if (
                    (actual_cpu[~live_rows] != 0).any().item()
                    or (ref_cpu[~live_rows] != 0).any().item()
                ):
                    return math.inf

                if live_rows.any().item():
                    actual_live = actual_cpu[live_rows]
                    ref_live = ref_cpu[live_rows]
                    err = (actual_live - ref_live).abs().amax(dim=1)
                    peak = ref_live.abs().amax(dim=1).clamp_min(1.0e-6)
                    worst = max(worst, (err / peak).max().item())
        finally:
            valid.copy_(masks["mixed"].to(dtype=torch.float32))
            torch.npu.synchronize()
        return worst

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=TOL)
