import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""kernel_cap.py: TP1、64 Q 头、64 维 RoPE 的入口前捕获代理。"""

import math
import os

import torch
import torch_npu
import pypto

import cap_bench_lib


TOKENS = int(os.environ.get("HBG_T", "96"))
if TOKENS not in (6, 24, 96, 192):
    raise ValueError("HBG_T must be one of 6, 24, 96, 192")

Q_HEADS = 64
ROPE_DIM = 64
LATENT_DIM = 512
EPS = 1e-6
TOL = 0.03125


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def latent_norm(
    latent: pypto.Tensor((TOKENS, LATENT_DIM), pypto.DT_BF16),
    weight: pypto.Tensor((LATENT_DIM,), pypto.DT_BF16),
    output: pypto.Tensor((TOKENS, LATENT_DIM), pypto.DT_BF16),
):
    pypto.set_vec_tile_shapes(2, 512)
    output[:] = pypto.rms_norm(latent, weight, epsilon=EPS)


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)
    device = torch.device("npu:0")
    dtype = torch.bfloat16

    latent = torch.randn((TOKENS, LATENT_DIM), dtype=dtype).to(device)
    weight = (torch.rand(LATENT_DIM, dtype=torch.float32) + 0.5).to(
        device=device, dtype=dtype
    )
    latent_out = torch.empty((TOKENS, LATENT_DIM), device=device, dtype=dtype)

    rope_input = torch.randn(
        (1, Q_HEADS + 1, TOKENS, ROPE_DIM), dtype=dtype
    ).to(device)
    query_rope = rope_input.narrow(1, 0, Q_HEADS)
    key_rope = rope_input.narrow(1, Q_HEADS, 1)

    angles = torch.randn((1, 1, TOKENS, ROPE_DIM // 2), dtype=torch.float32)
    cos_half = angles.cos()
    sin_half = angles.sin()
    cosine = torch.cat((cos_half, cos_half), dim=-1).to(
        device=device, dtype=dtype
    )
    sine = torch.cat((sin_half, sin_half), dim=-1).to(
        device=device, dtype=dtype
    )

    def pto_fn():
        latent_norm(latent, weight, latent_out)
        rope_out = torch_npu.npu_rotary_mul(rope_input, cosine, sine)
        return (
            rope_out.narrow(1, 0, Q_HEADS),
            latent_out,
            rope_out.narrow(1, Q_HEADS, 1),
        )

    def cann_fn():
        norm_out = torch_npu.npu_rms_norm(latent, weight, epsilon=EPS)[0]
        query_out = torch_npu.npu_rotary_mul(query_rope, cosine, sine)
        key_out = torch_npu.npu_rotary_mul(key_rope, cosine, sine)
        return query_out, norm_out, key_out

    def check_fn():
        actual = pto_fn()
        expected = cann_fn()
        errors = torch.stack(
            [
                (actual_out.float() - expected_out.float()).abs().amax()
                for actual_out, expected_out in zip(actual, expected)
            ]
        )
        maxdiff = errors.amax().item()
        return maxdiff if math.isfinite(maxdiff) else float("inf")

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=TOL)
