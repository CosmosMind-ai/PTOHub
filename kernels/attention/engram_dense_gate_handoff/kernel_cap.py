import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""engram_dense_gate_handoff: standalone NPUGraph replay candidate.

Run: python kernel_cap.py
Other static shapes: ENGRAM_CAPTURE_T=6|24|96|192, one shape per process.

Demo contract: projection supplies key and value; main supplies query.
Both sides use unweighted RMS normalization. The row score is scaled by
1/sqrt(H), transformed by signed-sqrt and sigmoid, and rounded to BF16
before multiplication by value. The output is the shortconv input buffer;
shortconv itself, lookups, and residual/state updates are not timed.
"""

import math
import os

import torch
import torch_npu
import pypto

import cap_bench_lib


TOKENS = int(os.environ.get("ENGRAM_CAPTURE_T", "96"))
if TOKENS not in (6, 24, 96, 192):
    raise ValueError("ENGRAM_CAPTURE_T must be one of 6, 24, 96, 192")

HIDDEN = 5120
INV_HIDDEN = 1.0 / HIDDEN
INV_SQRT_HIDDEN = 1.0 / math.sqrt(HIDDEN)
RMS_EPS = 1e-6
SQRT_FLOOR = 1e-6
TOL = 2.0 ** -6


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def engram_dense_gate_handoff(
    projection: pypto.Tensor((TOKENS, HIDDEN), pypto.DT_BF16),
    main: pypto.Tensor((TOKENS, HIDDEN), pypto.DT_BF16),
    sigmoid_lanes: pypto.Tensor((TOKENS, 2), pypto.DT_FP32),
    shortconv_input: pypto.Tensor((TOKENS, HIDDEN), pypto.DT_BF16),
):
    pypto.set_vec_tile_shapes(1, 5120)

    key = pypto.cast(projection, pypto.DT_FP32)
    query = pypto.cast(main, pypto.DT_FP32)
    key_sq_sum = pypto.sum(pypto.mul(key, key), -1, True)
    query_sq_sum = pypto.sum(pypto.mul(query, query), -1, True)
    dot = pypto.sum(pypto.mul(key, query), -1, True)

    key_inv_rms = pypto.rsqrt(
        pypto.add(pypto.mul(key_sq_sum, INV_HIDDEN), RMS_EPS)
    )
    query_inv_rms = pypto.rsqrt(
        pypto.add(pypto.mul(query_sq_sum, INV_HIDDEN), RMS_EPS)
    )
    score = pypto.mul(
        pypto.mul(pypto.mul(dot, key_inv_rms), query_inv_rms),
        INV_SQRT_HIDDEN,
    )

    magnitude = pypto.abs(score)
    gap = pypto.add(pypto.mul(magnitude, -1.0), SQRT_FLOOR)
    sqrt_arg = pypto.add(
        magnitude, pypto.mul(pypto.add(gap, pypto.abs(gap)), 0.5)
    )
    signed_root = pypto.mul(score, pypto.rsqrt(sqrt_arg))

    logits = pypto.mul(sigmoid_lanes, signed_root)
    probs = pypto.softmax(logits, -1)
    gate = pypto.sum(pypto.mul(probs, sigmoid_lanes), -1, True)
    gate_bf16 = pypto.cast(gate, pypto.DT_BF16)
    gated = pypto.mul(key, pypto.cast(gate_bf16, pypto.DT_FP32))
    shortconv_input[:] = pypto.cast(gated, pypto.DT_BF16)


def build():
    torch.npu.set_device(0)
    generator = torch.Generator(device="cpu").manual_seed(20261202)

    projection_host = torch.randn(
        (TOKENS, HIDDEN), dtype=torch.float32, generator=generator
    ).clamp_(-3.0, 3.0)
    main_host = torch.randn(
        (TOKENS, HIDDEN), dtype=torch.float32, generator=generator
    ).clamp_(-3.0, 3.0)

    main_host[0].zero_()
    main_host[1].copy_(projection_host[1])
    main_host[2].copy_(-projection_host[2])
    projection_host[3].zero_()

    projection = projection_host.to(torch.bfloat16).npu()
    main = main_host.to(torch.bfloat16).npu()
    sigmoid_lanes = (
        torch.tensor([[0.0, 1.0]], dtype=torch.float32)
        .repeat(TOKENS, 1)
        .npu()
    )
    shortconv_input_pto = torch.empty_like(projection)
    shortconv_input_cann = torch.empty_like(projection)

    def pto_fn():
        engram_dense_gate_handoff(
            projection, main, sigmoid_lanes, shortconv_input_pto
        )

    def cann_fn():
        key = projection.float()
        query = main.float()
        key_norm = key * torch.rsqrt(
            key.square().mean(dim=-1, keepdim=True) + RMS_EPS
        )
        query_norm = query * torch.rsqrt(
            query.square().mean(dim=-1, keepdim=True) + RMS_EPS
        )
        score = (
            (key_norm * query_norm).sum(dim=-1, keepdim=True)
            * INV_SQRT_HIDDEN
        )
        signed_root = score.sign() * score.abs().clamp_min(SQRT_FLOOR).sqrt()
        gate_bf16 = signed_root.sigmoid().to(torch.bfloat16)
        torch.mul(projection, gate_bf16, out=shortconv_input_cann)

    def check_fn():
        pto_fn()
        cann_fn()
        diff = (shortconv_input_pto.float() - shortconv_input_cann.float()).abs()
        maxdiff = diff.amax().item()
        return maxdiff if math.isfinite(maxdiff) else float("inf")

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=TOL)
