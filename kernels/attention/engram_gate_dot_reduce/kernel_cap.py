import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""kernel_cap.py: BF16 inputs -> FP32 row dot -> approximate scalar gate."""

import math

import torch
import torch_npu
import pypto

import cap_bench_lib


T, H = 96, 5120
INV_SQRT_H = 1.0 / math.sqrt(H)
TOL = 1e-4


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def engram_gate_dot_reduce(
    query: pypto.Tensor((T, H), pypto.DT_BF16),
    key: pypto.Tensor((T, H), pypto.DT_BF16),
    unit_weight: pypto.Tensor((1,), pypto.DT_FP32),
    gate_out: pypto.Tensor((T, 1), pypto.DT_FP32),
):
    pypto.set_vec_tile_shapes(1, 1280)
    query_fp32 = pypto.cast(query, pypto.DT_FP32)
    key_fp32 = pypto.cast(key, pypto.DT_FP32)
    row_dot = pypto.sum(pypto.mul(query_fp32, key_fp32), -1)
    score = pypto.mul(pypto.reshape(row_dot, [96, 1]), INV_SQRT_H)
    signed_gate = pypto.rms_norm(score, unit_weight, epsilon=1.0)
    gate_out[:] = pypto.mul(signed_gate, 0.5) + 0.5


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)

    query = torch.randn(T, H, dtype=torch.bfloat16).npu()
    key = torch.randn(T, H, dtype=torch.bfloat16).npu()
    unit_weight = torch.ones(1, dtype=torch.float32).npu()
    gate_pto = torch.full((T, 1), float("nan"), dtype=torch.float32).npu()
    gate_cann = torch.empty_like(gate_pto)

    def pto_fn():
        engram_gate_dot_reduce(query, key, unit_weight, gate_pto)

    def cann_fn():
        product = torch.mul(query.float(), key.float())
        row_dot = torch.sum(product, dim=-1, keepdim=True)
        score = torch.mul(row_dot, INV_SQRT_H)
        signed_gate = torch_npu.npu_rms_norm(
            score, unit_weight, epsilon=1.0
        )[0]
        torch.add(torch.mul(signed_gate, 0.5), 0.5, out=gate_cann)

    def check_fn():
        pto_fn()
        cann_fn()
        error = (gate_pto - gate_cann).abs().max()
        torch.npu.synchronize()
        maxdiff = error.item()
        return maxdiff if math.isfinite(maxdiff) else float("inf")

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=TOL)
