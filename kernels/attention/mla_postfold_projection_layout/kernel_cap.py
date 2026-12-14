import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""MLA postfold layout: standalone synthetic CANN capture precheck."""

import sys

import torch
import torch_npu

import cap_bench_lib


TOKENS = 192
GLOBAL_HEADS = 64
TP_SIZE = 8
LOCAL_HEADS = GLOBAL_HEADS // TP_SIZE
VALUE_WIDTH = 128
OUTPUT_DTYPE = torch.bfloat16
TOL = 0.02


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)

    folded = torch.empty(
        (LOCAL_HEADS, TOKENS, VALUE_WIDTH), dtype=torch.float32
    ).uniform_(-1.0, 1.0).npu()
    token_major = folded.permute(1, 0, 2)
    projection_shape = (TOKENS, LOCAL_HEADS * VALUE_WIDTH)

    def pto_fn():
        packed = token_major.to(
            dtype=OUTPUT_DTYPE,
            memory_format=torch.contiguous_format,
        )
        return packed.view(projection_shape)

    def cann_fn():
        casted = token_major.to(
            dtype=OUTPUT_DTYPE,
            memory_format=torch.preserve_format,
        )
        return casted.contiguous().view(projection_shape)

    def check_fn():
        actual = pto_fn()
        expected = cann_fn()
        if (
            actual.shape != projection_shape
            or actual.dtype != OUTPUT_DTYPE
            or not actual.is_contiguous()
        ):
            raise RuntimeError("unexpected projection input ABI")

        actual_fp32 = actual.float()
        expected_fp32 = expected.float()
        peak_error = (actual_fp32 - expected_fp32).abs().amax()
        peak_reference = expected_fp32.abs().amax().clamp_min(1e-12)
        return (peak_error / peak_reference).item()

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    print("Synthetic CANN vs CANN precheck; no PyPTO kernel.", file=sys.stderr)
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=TOL)
