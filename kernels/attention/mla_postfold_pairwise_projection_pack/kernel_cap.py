import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""MLA pairwise projection pack: synthetic Torch-NPU capture smoke test.

This file does not bind to vLLM-Ascend or supply a PyPTO kernel.
PTO_MLA_CAPTURE_T selects one static shape: 96 or 192.

The synthetic source is [token, lane, pair, width]. The projection input
is contiguous [token, pair, lane, width], flattened to [token, 64 * width].
Destination heads 2*p and 2*p+1 read source heads p and 32+p respectively.

All buffers and views are created before capture. The reference deliberately
materializes three stages to exercise the bench, not to model production time.
"""

import math
import os

import torch
import torch_npu

import cap_bench_lib


HEADS = 64
LANES = 2
PAIRS = HEADS // LANES
WIDTH = 512
TOL = math.nextafter(0.02, 0.0)


def build():
    tokens_text = os.environ.get("PTO_MLA_CAPTURE_T", "192")
    if tokens_text not in ("96", "192"):
        raise ValueError("PTO_MLA_CAPTURE_T must be 96 or 192")
    tokens = int(tokens_text)

    torch.npu.set_device(0)
    torch.manual_seed(0)

    source = torch.randn(
        (tokens, LANES, PAIRS, WIDTH), dtype=torch.float32
    ).npu()
    pair_major = source.transpose(1, 2)

    packed_shape = (tokens, PAIRS, LANES, WIDTH)
    layout_fp32 = torch.empty(packed_shape, dtype=torch.float32, device=source.device)
    cast_bf16 = torch.empty(packed_shape, dtype=torch.bfloat16, device=source.device)
    projection_shape = (tokens, HEADS * WIDTH)
    reference = torch.empty(
        projection_shape, dtype=torch.bfloat16, device=source.device
    )
    output = torch.empty_like(reference)

    reference_pack = reference.view(packed_shape)
    output_pack = output.view(packed_shape)

    def pto_fn():
        """Harness candidate slot; this is a Torch-NPU op, not PyPTO."""
        output_pack.copy_(pair_major)

    def cann_fn():
        layout_fp32.copy_(pair_major)
        cast_bf16.copy_(layout_fp32)
        reference_pack.copy_(cast_bf16)

    def check_fn():
        pto_fn()
        cann_fn()
        torch.npu.synchronize()

        actual = output.cpu().float()
        expected = reference.cpu().float()
        if not torch.isfinite(actual).all() or not torch.isfinite(expected).all():
            return math.inf

        relative_error = (actual - expected).abs() / expected.abs().clamp_min(1e-6)
        return relative_error.max().item()

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    print("SYNTHETIC_SMOKE_ONLY: Torch-NPU candidate; no production verdict", flush=True)
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=TOL)
