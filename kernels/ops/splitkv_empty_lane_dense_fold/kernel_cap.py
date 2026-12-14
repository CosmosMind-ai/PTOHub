import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""Dense split-KV fold capture bench; no page tables or runtime gather."""

import math
import os

import cap_bench_lib
import pypto
import torch
import torch_npu

HEADS = 64
WIDTH = 512
TOL = 0.02
MASK_LOGIT = -65536.0

TOKENS = int(os.environ.get("SPLITKV_T", "24"))
SPLITS = int(os.environ.get("SPLITKV_SPLITS", "8"))

if TOKENS not in (6, 24, 96) or SPLITS not in (4, 8):
    raise ValueError("SPLITKV_T must be 6/24/96; SPLITKV_SPLITS must be 4/8")

ROWS = TOKENS * HEADS


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def fold_pto(
    partial: pypto.Tensor((ROWS, SPLITS, WIDTH), pypto.DT_BF16),
    lse: pypto.Tensor((ROWS, SPLITS), pypto.DT_FP32),
    live: pypto.Tensor((ROWS, SPLITS), pypto.DT_FP32),
    out: pypto.Tensor((ROWS, WIDTH), pypto.DT_BF16),
):
    pypto.set_vec_tile_shapes(16, SPLITS)
    inactive = pypto.add(pypto.mul(live, -1.0), 1.0)
    logits = pypto.add(pypto.mul(lse, live), pypto.mul(inactive, MASK_LOGIT))
    peak = pypto.amax(logits, 1, True)
    centered = pypto.add(logits, pypto.mul(peak, -1.0))
    mass = pypto.exp(centered)
    total = pypto.sum(mass, 1, True)
    weights = pypto.mul(pypto.div(mass, total), live)

    pypto.set_vec_tile_shapes(4, SPLITS, 64)
    weights_3d = pypto.reshape(weights, (ROWS, SPLITS, 1))
    products = pypto.mul(pypto.cast(partial, pypto.DT_FP32), weights_3d)
    merged = pypto.sum(products, 1, False)

    pypto.set_vec_tile_shapes(4, 64)
    out[:] = pypto.cast(merged, pypto.DT_BF16)


def _make_inputs():
    """Flat rows are token-major, then head; valid logits are in [-10000, 10000]."""
    generator = torch.Generator(device="cpu").manual_seed(0)

    row_index = torch.arange(ROWS)
    split_index = torch.arange(SPLITS)
    lane_count = row_index % (SPLITS + 1)
    rotation = row_index // (SPLITS + 1)
    live_cpu = (
        (split_index[None, :] - rotation[:, None]) % SPLITS
        < lane_count[:, None]
    )

    lse_cpu = torch.randn(ROWS, SPLITS, generator=generator).mul_(4.0)
    group = SPLITS + 1
    lse_cpu[:group] = -10000.0 + split_index
    lse_cpu[group : 2 * group] = 10000.0 - split_index
    lse_cpu.masked_fill_(~live_cpu, 10000.0)

    partial_cpu = torch.empty(ROWS, SPLITS, WIDTH, dtype=torch.bfloat16)
    partial_cpu.uniform_(-1.0, 1.0, generator=generator)
    partial_cpu.masked_fill_(~live_cpu.unsqueeze(-1), 32.0)

    return (
        partial_cpu.npu(),
        lse_cpu.npu(),
        live_cpu.to(torch.float32).npu(),
        (lane_count == 0).npu(),
        (lane_count == 1).npu(),
    )


def build():
    torch.npu.set_device(0)
    partial, lse, live, empty_rows, singleton_rows = _make_inputs()
    out_pto = torch.empty(
        (ROWS, WIDTH), device=partial.device, dtype=torch.bfloat16
    )

    def pto_fn():
        fold_pto(partial, lse, live, out_pto)

    def cann_fn():
        inactive = live == 0.0
        logits = lse.masked_fill(inactive, MASK_LOGIT)
        weights = torch.softmax(logits, dim=1).masked_fill(inactive, 0.0)
        products = partial.float() * weights.unsqueeze(-1)
        return products.sum(dim=1).to(torch.bfloat16)

    def check_fn():
        pto_fn()
        reference = cann_fn().float()
        actual = out_pto.float()

        row_error = (actual - reference).abs().amax(dim=1)
        row_scale = reference.abs().amax(dim=1).clamp_min(1e-6)
        maxdiff = (row_error / row_scale).amax().item()

        empty_error = torch.where(
            empty_rows,
            torch.maximum(actual.abs().amax(dim=1), reference.abs().amax(dim=1)),
            0.0,
        ).amax().item()
        singleton_error = torch.where(singleton_rows, row_error, 0.0).amax().item()

        if not math.isfinite(maxdiff) or empty_error != 0.0 or singleton_error != 0.0:
            return float("inf")
        return maxdiff

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=TOL)
