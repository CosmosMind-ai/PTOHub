import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""FULL_DECODE_ONLY candidate for moe_local_weighted_fold, T=24 or T=96.

Both paths time the same layout materialization, then perform FP32 weighted
fold and residual add with a single BF16 output rounding. The standalone
fixture models layout materialization as a slot-major to token-major copy.
For production A/B, retain the actual upstream layout producer in both
paths; the PTO kernel consumes its output and does not replace it.

cap_bench_lib owns warmup, capture, and replay. The 18/30 us targets for
T=24/96 are production review thresholds, not assumed measurements.
"""

import argparse
import math

import torch
import torch_npu
import pypto

import cap_bench_lib


HIDDEN = 5120
TOPK = 6


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def fold_24(
    experts: pypto.Tensor((24, 6, 5120), pypto.DT_BF16),
    weights: pypto.Tensor((24, 6), pypto.DT_FP32),
    residual: pypto.Tensor((24, 5120), pypto.DT_BF16),
    output: pypto.Tensor((24, 5120), pypto.DT_BF16),
):
    pypto.set_vec_tile_shapes(6, 512)
    rows = pypto.cast(pypto.reshape(experts, [144, 5120]), pypto.DT_FP32)
    scales = pypto.reshape(weights, [144, 1])
    weighted = pypto.mul(rows, scales)

    pypto.set_vec_tile_shapes(1, 6, 512)
    folded = pypto.sum(pypto.reshape(weighted, [24, 6, 5120]), 1, True)

    pypto.set_vec_tile_shapes(1, 512)
    joined = pypto.add(
        pypto.reshape(folded, [24, 5120]),
        pypto.cast(residual, pypto.DT_FP32),
    )
    output[:] = pypto.cast(joined, pypto.DT_BF16)


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def fold_96(
    experts: pypto.Tensor((96, 6, 5120), pypto.DT_BF16),
    weights: pypto.Tensor((96, 6), pypto.DT_FP32),
    residual: pypto.Tensor((96, 5120), pypto.DT_BF16),
    output: pypto.Tensor((96, 5120), pypto.DT_BF16),
):
    pypto.set_vec_tile_shapes(6, 512)
    rows = pypto.cast(pypto.reshape(experts, [576, 5120]), pypto.DT_FP32)
    scales = pypto.reshape(weights, [576, 1])
    weighted = pypto.mul(rows, scales)

    pypto.set_vec_tile_shapes(1, 6, 512)
    folded = pypto.sum(pypto.reshape(weighted, [96, 6, 5120]), 1, True)

    pypto.set_vec_tile_shapes(1, 512)
    joined = pypto.add(
        pypto.reshape(folded, [96, 5120]),
        pypto.cast(residual, pypto.DT_FP32),
    )
    output[:] = pypto.cast(joined, pypto.DT_BF16)


def build(tokens=24):
    kernel = {24: fold_24, 96: fold_96}[tokens]
    torch.npu.set_device(0)
    torch.manual_seed(0)

    slot_major = torch.randn(TOPK, tokens, HIDDEN, dtype=torch.bfloat16).npu()
    token_major_view = slot_major.transpose(0, 1)
    weights = torch.softmax(torch.randn(tokens, TOPK, dtype=torch.float32), dim=1).npu()
    weight_columns = weights.unsqueeze(-1)
    residual = torch.randn(tokens, HIDDEN, dtype=torch.bfloat16).npu()

    experts_pto = torch.empty(
        (tokens, TOPK, HIDDEN), dtype=torch.bfloat16, device="npu"
    )
    experts_cann = torch.empty_like(experts_pto)
    output_pto = torch.empty_like(residual)
    output_cann = torch.empty_like(residual)
    weighted_cann = torch.empty(
        (tokens, TOPK, HIDDEN), dtype=torch.float32, device="npu"
    )
    folded_cann = torch.empty(
        (tokens, HIDDEN), dtype=torch.float32, device="npu"
    )

    def materialize_into(destination):
        destination.copy_(token_major_view)

    def pto_fn():
        materialize_into(experts_pto)
        kernel(experts_pto, weights, residual, output_pto)

    def cann_fn():
        materialize_into(experts_cann)
        torch.mul(experts_cann, weight_columns, out=weighted_cann)
        torch.sum(weighted_cann, dim=1, out=folded_cann)
        torch.add(folded_cann, residual, out=output_cann)

    def check_fn():
        pto_fn()
        cann_fn()
        maxdiff = (output_pto.float() - output_cann.float()).abs().max().item()
        return maxdiff if math.isfinite(maxdiff) else math.inf

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, choices=(24, 96), default=24)
    args = parser.parse_args()

    pto_fn, cann_fn, check_fn = build(args.tokens)
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=0.02)
