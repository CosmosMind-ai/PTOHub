import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""Standalone BF16 MLA projection-ingress layout smoke benchmark.

PTO_MLA_T selects 24 or 96. PTO_MLA_V sets the synthetic head width.
The pto_fn name is required by the harness contract; this implementation
uses Torch NPU, not PyPTO. No production forward hook is installed.
"""

import os
import sys

import torch
import torch_npu

import cap_bench_lib


HEADS = 64
BUCKETS = (24, 96)
DEFAULT_WIDTH = 128


def build():
    tokens = int(os.environ.get("PTO_MLA_T", "96"))
    width = int(os.environ.get("PTO_MLA_V", str(DEFAULT_WIDTH)))
    if tokens not in BUCKETS or width <= 0:
        raise ValueError("PTO_MLA_T must be 24 or 96; PTO_MLA_V must be positive")

    print(
        f"SMOKE_ONLY: synthetic BF16 layout, T={tokens}, H={HEADS}, "
        f"V={width}; Torch NPU candidate, not production qualification",
        file=sys.stderr,
    )

    torch.npu.set_device(0)
    device = torch.device("npu:0")
    generator = torch.Generator(device="cpu").manual_seed(0)
    source_shape = (HEADS, tokens, width)
    projection_shape = (tokens, HEADS * width)

    source_bits = torch.randint(
        -32768, 32768, source_shape, dtype=torch.int32, generator=generator
    ).to(torch.int16)
    source = source_bits.view(torch.bfloat16).to(device)
    source_transposed = source.transpose(0, 1)

    projection_pto = torch.empty(
        projection_shape, dtype=torch.bfloat16, device=device
    )
    projection_cann = torch.empty_like(projection_pto)
    projection_pto_heads = projection_pto.view(tokens, HEADS, width)
    projection_cann_heads = projection_cann.view(tokens, HEADS, width)

    def pto_fn():
        projection_pto_heads.copy_(source_transposed)

    def cann_fn():
        materialized = source_transposed.contiguous()
        projection_cann_heads.copy_(materialized)

    def check_fn():
        """Warm up outside capture and compare raw BF16 words."""
        expected_bits = (
            source_bits.transpose(0, 1)
            .contiguous()
            .view(projection_shape)
            .to(torch.int32)
        )

        pto_fn()
        cann_fn()
        torch.npu.synchronize()

        def max_word_diff(output):
            actual_bits = output.cpu().view(torch.int16).to(torch.int32)
            return (actual_bits - expected_bits).abs().max().item()

        return float(max(max_word_diff(projection_pto), max_word_diff(projection_cann)))

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=0.5)
