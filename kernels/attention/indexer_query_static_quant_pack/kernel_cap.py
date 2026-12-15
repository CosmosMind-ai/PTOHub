import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""Synthetic smoke test for fused indexer query quantization and packing."""

import argparse
import math

import torch
import torch_npu

import cap_bench_lib


CAPTURE_TOKENS = (6, 24, 96)
SMOKE_HEADS = 4
SMOKE_HEAD_DIM = 128
SCALE_LIMIT = 0.02


def build(tokens=24):
    if tokens not in CAPTURE_TOKENS:
        raise ValueError("tokens must be one of 6, 24, 96")

    torch.npu.set_device(0)
    rows = tokens * SMOKE_HEADS
    quant_shape = (tokens, SMOKE_HEADS, SMOKE_HEAD_DIM)
    scale_shape = (tokens, SMOKE_HEADS)

    generator = torch.Generator().manual_seed(0)
    row_ids = torch.arange(rows)
    row_steps = torch.tensor([0.125, 0.25, 0.5, 1.0])[row_ids % 4]
    row_signs = torch.where((row_ids // 4) % 2 == 0, 1.0, -1.0)

    coordinates = torch.randint(
        -126, 127, (rows, SMOKE_HEAD_DIM), generator=generator
    ).float()
    coordinates[:, 0::2] += 0.25
    coordinates[:, 1::2] -= 0.25
    coordinates[:, -1] = 127.0 * row_signs
    query_rows = (coordinates * row_steps[:, None]).to(torch.float16).npu()

    def pto_fn():
        """Harness slot for the fused CANN operator; not a PyPTO kernel."""
        quant_rows, scale_rows = torch_npu.npu_dynamic_quant(query_rows)
        return quant_rows.view(quant_shape), scale_rows.view(scale_shape)

    def cann_fn():
        """Unfused NPU numerical oracle; not the deployed Triton baseline."""
        values = query_rows.float()
        absmax = values.abs().amax(dim=-1, keepdim=True)
        dequant_scale = absmax / 127.0
        quant_multiplier = dequant_scale.reciprocal()
        quant_rows = (values * quant_multiplier).round().to(torch.int8)
        return quant_rows.view(quant_shape), dequant_scale.view(scale_shape)

    def check_fn():
        quant_actual, scale_actual = pto_fn()
        quant_ref, scale_ref = cann_fn()
        if (
            quant_actual.dtype != torch.int8
            or scale_actual.dtype != torch.float32
            or not quant_actual.is_contiguous()
            or not scale_actual.is_contiguous()
        ):
            return math.inf

        quant_mismatch = (quant_actual != quant_ref).any()
        relative_diff = ((scale_actual - scale_ref).abs() / scale_ref).amax()
        if quant_mismatch.item():
            return math.inf
        maxdiff = relative_diff.item()
        return maxdiff if math.isfinite(maxdiff) and maxdiff < SCALE_LIMIT else math.inf

    return pto_fn, cann_fn, check_fn


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, choices=CAPTURE_TOKENS, default=24)
    args = parser.parse_args()

    pto_fn, cann_fn, check_fn = build(args.tokens)
    maxdiff = check_fn()
    print(
        f"SMOKE_ONLY T={args.tokens} heads={SMOKE_HEADS} "
        f"head_dim={SMOKE_HEAD_DIM}: fused CANN vs numerical oracle; "
        "not a production baseline",
        flush=True,
    )
    cap_bench_lib.verdict(
        pto_fn, cann_fn, maxdiff, tol=math.nextafter(SCALE_LIMIT, 0.0)
    )


if __name__ == "__main__":
    main()
