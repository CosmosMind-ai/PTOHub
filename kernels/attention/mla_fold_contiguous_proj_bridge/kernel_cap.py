import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""MLA fold-to-projection capture microbenchmark.

PTO_MLA_T=24|96 and PTO_MLA_SPLITS=4|8 select one static shape.
The synthetic pack ABI uses common-max FP32 partials, not raw split LSE.
"""

import math
import os

import torch
import torch_npu
import pypto

import cap_bench_lib


TOKENS = int(os.environ.get("PTO_MLA_T", "24"))
SPLITS = int(os.environ.get("PTO_MLA_SPLITS", "4"))
HEADS = 64
VALUE_WIDTH = 512
ROWS = HEADS * TOKENS
HEAD_VALUES = TOKENS * VALUE_WIDTH
PROJ_WIDTH = HEADS * VALUE_WIDTH
TOL = math.nextafter(0.02, 0.0)

if TOKENS not in (24, 96) or SPLITS not in (4, 8):
    raise ValueError("supported static shapes: T=24/96, splits=4/8")


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def pto_into(
    numerator: pypto.Tensor((SPLITS, ROWS * VALUE_WIDTH), pypto.DT_FP32),
    denominator: pypto.Tensor((SPLITS, ROWS), pypto.DT_FP32),
    output: pypto.Tensor((TOKENS, PROJ_WIDTH), pypto.DT_BF16),
):
    pypto.set_vec_tile_shapes(SPLITS, VALUE_WIDTH)
    for head in pypto.loop(0, HEADS, 1, name="heads", idx_name="head"):
        num_begin = head * HEAD_VALUES
        den_begin = head * TOKENS
        out_begin = head * VALUE_WIDTH

        num_sum = pypto.sum(
            numerator[:, num_begin : num_begin + HEAD_VALUES], 0
        )
        den_sum = pypto.sum(
            denominator[:, den_begin : den_begin + TOKENS], 0
        )
        num_rows = pypto.reshape(num_sum, [TOKENS, VALUE_WIDTH])
        den_rows = pypto.reshape(den_sum, [TOKENS, 1])
        normalized = pypto.div(num_rows, den_rows)
        output[:, out_begin : out_begin + VALUE_WIDTH] = pypto.cast(
            normalized, pypto.DT_BF16
        )


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)
    device = torch.device("npu:0")

    denominator = torch.rand(
        (SPLITS, ROWS), device=device, dtype=torch.float32
    ).mul_(0.75).add_(0.25)
    denominator[1::2, ::5] = 0.0
    denominator[1:, -TOKENS:] = 0.0
    denominator[0, -TOKENS:] = 1.0

    partials = torch.rand(
        (SPLITS, ROWS, VALUE_WIDTH), device=device, dtype=torch.float32
    ).mul_(2.0).sub_(1.0)
    partials.mul_(denominator.unsqueeze(-1))
    partials[:, -TOKENS:, :] = 0.0
    numerator = partials.view(SPLITS, ROWS * VALUE_WIDTH)

    pto_out = torch.empty(
        (TOKENS, PROJ_WIDTH), device=device, dtype=torch.bfloat16
    )
    cann_out = torch.empty_like(pto_out)
    cann_dst = cann_out.view(TOKENS, HEADS, VALUE_WIDTH)

    def pto_fn():
        pto_into(numerator, denominator, pto_out)

    def cann_fn():
        num_sum = numerator.sum(dim=0).view(HEADS, TOKENS, VALUE_WIDTH)
        den_sum = denominator.sum(dim=0).view(HEADS, TOKENS, 1)
        normalized = num_sum / den_sum
        cann_dst.copy_(normalized.transpose(0, 1))

    def check_fn():
        pto_fn()
        cann_fn()
        maxdiff = (pto_out.float() - cann_out.float()).abs().amax().item()
        return maxdiff if math.isfinite(maxdiff) else math.inf

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=TOL)
