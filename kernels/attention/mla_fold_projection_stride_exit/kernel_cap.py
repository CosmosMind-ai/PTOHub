import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""MLA split-KV fold capture benchmark for T=24/96 and 64 heads."""

import math
import os

import torch
import torch_npu
import pypto

import cap_bench_lib


T = int(os.environ.get("MLA_FOLD_T", "24"))
if T not in (24, 96):
    raise ValueError("MLA_FOLD_T must be 24 or 96")

HEADS = 64
SPLITS = 8
LATENT = 512
ROWS = T * HEADS
TOL = math.nextafter(0.02, 0.0)


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def mla_fold_p(
    lse: pypto.Tensor((ROWS, SPLITS), pypto.DT_FP32),
    partial: pypto.Tensor((ROWS, SPLITS, LATENT), pypto.DT_FP32),
    out: pypto.Tensor((ROWS, LATENT), pypto.DT_BF16),
):
    pypto.set_vec_tile_shapes(16, 8)
    row_max = pypto.amax(lse, -1, True)
    exps = pypto.exp(pypto.sub(lse, row_max))
    denom = pypto.sum(exps, -1, True)
    weight = pypto.div(exps, denom)
    weight_col = pypto.reshape(weight, [ROWS, SPLITS, 1])

    # Each full FP32 tile is 8 KiB. Twelve such buffers total 96 KiB.
    pypto.set_vec_tile_shapes(1, 8, 256)
    weighted = pypto.mul(partial, weight_col)
    folded = pypto.sum(weighted, 1, True)

    pypto.set_vec_tile_shapes(4, 256)
    folded_rows = pypto.reshape(folded, [ROWS, LATENT])
    out[:] = pypto.cast(folded_rows, pypto.DT_BF16, pypto.CastMode.CAST_RINT)


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)
    device = torch.device("npu:0")

    lse = torch.empty((ROWS, SPLITS), dtype=torch.float32, device=device)
    partial = torch.empty(
        (ROWS, SPLITS, LATENT), dtype=torch.float32, device=device
    )

    # Row r = token * HEADS + head. Both output views share this mapping.
    pto_projection = torch.empty(
        (T, HEADS * LATENT), dtype=torch.bfloat16, device=device
    )
    cann_projection = torch.empty_like(pto_projection)
    pto_rows = pto_projection.view(ROWS, LATENT)
    cann_rows = cann_projection.view(ROWS, LATENT)

    # Construct the padding mask on the host, then keep it on the device.
    row_ids = torch.arange(ROWS)
    valid_count = row_ids.remainder(SPLITS) + 1
    valid_count[::17] = 1
    invalid = (
        torch.arange(SPLITS).view(1, SPLITS) >= valid_count.view(ROWS, 1)
    ).to(device)
    invalid_partial = invalid.unsqueeze(-1)

    def load_dense():
        lse.uniform_(-4.0, 4.0)
        partial.uniform_(-1.0, 1.0)

    def load_padded():
        lse.uniform_(-12.0, 12.0).add_(80.0)
        partial.uniform_(-1.0, 1.0)
        lse.masked_fill_(invalid, float("-inf"))
        partial.masked_fill_(invalid_partial, 0.0)
        # Dummy rows keep split 0 finite and contribute zero to the output.
        lse[::17, 0].zero_()
        partial[::17].zero_()

    def pto_fn():
        mla_fold_p(lse, partial, pto_rows)

    def cann_fn():
        weight = torch.softmax(lse, dim=-1)
        weighted = partial * weight.unsqueeze(-1)
        folded = weighted.sum(dim=1)
        cann_rows.copy_(folded)

    def check_fn():
        maxdiff = 0.0
        for load_case in (load_dense, load_padded):
            load_case()
            pto_fn()
            cann_fn()

            got = pto_projection.float()
            ref = cann_projection.float()
            abs_max = (got - ref).abs().amax().item()
            ref_max = ref.abs().amax().item()
            if not math.isfinite(abs_max) or not math.isfinite(ref_max):
                maxdiff = float("inf")
            else:
                # Enforce both the template's absolute gate and a
                # max-absolute-error gate normalized by the reference peak.
                normalized = abs_max / max(ref_max, 1e-12)
                maxdiff = max(maxdiff, abs_max, normalized)

        # The final case stays in the original allocations for both captures.
        return maxdiff

    load_padded()
    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=TOL)
