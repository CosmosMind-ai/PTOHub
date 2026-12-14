import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""Capture benchmark for engram_gate_project_consume.

默认 T=96；ENGRAM_CAPTURE_T=24 选择另一个静态编译档位。
输入是投影后的 key、hidden、value；输出是 shortconv 可直接消费的
连续 BF16 gated_value。计时截至 gated_value 写回。
"""

import math
import os

import torch
import torch_npu
import pypto

import cap_bench_lib


T = int(os.environ.get("ENGRAM_CAPTURE_T", "96"))
H = 5120
EPS = 1e-6
INV_SQRT_H = 1.0 / math.sqrt(H)
SQRT_ZERO_GUARD = 1e-30
TOL = 0.015625

if T not in (24, 96):
    raise ValueError("ENGRAM_CAPTURE_T must be 24 or 96")


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def engram_gate_project_consume(
    key: pypto.Tensor((T, H), pypto.DT_BF16),
    hidden: pypto.Tensor((T, H), pypto.DT_BF16),
    value: pypto.Tensor((T, H), pypto.DT_BF16),
    key_gamma: pypto.Tensor((H,), pypto.DT_BF16),
    hidden_gamma: pypto.Tensor((H,), pypto.DT_BF16),
    sigmoid_lanes: pypto.Tensor((T, 16), pypto.DT_FP32),
    gated_value: pypto.Tensor((T, H), pypto.DT_BF16),
):
    pypto.set_vec_tile_shapes(1, 1280)
    key_norm = pypto.rms_norm(key, key_gamma, epsilon=EPS)
    hidden_norm = pypto.rms_norm(hidden, hidden_gamma, epsilon=EPS)

    pypto.set_vec_tile_shapes(1, 5120)
    products = pypto.mul(
        pypto.cast(key_norm, pypto.DT_FP32),
        pypto.cast(hidden_norm, pypto.DT_FP32),
    )
    row_dot = pypto.sum(products, -1)

    pypto.set_vec_tile_shapes(1, 16)
    score = pypto.mul(pypto.reshape(row_dot, [T, 1]), INV_SQRT_H)
    signed_root = pypto.mul(
        score,
        pypto.rsqrt(pypto.add(pypto.abs(score), SQRT_ZERO_GUARD)),
    )
    logits = pypto.mul(sigmoid_lanes, signed_root)
    probs = pypto.softmax(logits, -1)
    gate = pypto.reshape(
        pypto.sum(pypto.mul(probs, sigmoid_lanes), -1),
        [T, 1],
    )

    pypto.set_vec_tile_shapes(1, 1280)
    gated_value[:] = pypto.cast(
        pypto.mul(pypto.cast(value, pypto.DT_FP32), gate),
        pypto.DT_BF16,
    )


def build():
    """构造持久设备张量，以及两个捕获闭包和一个捕获外检查闭包。

    sigmoid_lanes 每行八个 1、八个 0。softmax 后累加前八项等价于
    sigmoid(signed_root)；这是固定掩码，不读取 Engram 表。
    """
    torch.npu.set_device(0)
    torch.manual_seed(0)

    key_cpu = torch.randn(T, H, dtype=torch.bfloat16)
    hidden_cpu = torch.randn(T, H, dtype=torch.bfloat16)
    key_cpu[0].zero_()
    hidden_cpu[1].copy_(key_cpu[1])
    hidden_cpu[2].copy_(-key_cpu[2])

    key = key_cpu.npu()
    hidden = hidden_cpu.npu()
    value = torch.randn(T, H, dtype=torch.bfloat16).npu()
    key_gamma = (1.0 + 0.1 * torch.randn(H)).to(torch.bfloat16).npu()
    hidden_gamma = (1.0 + 0.1 * torch.randn(H)).to(torch.bfloat16).npu()

    sigmoid_lanes_cpu = torch.zeros(T, 16, dtype=torch.float32)
    sigmoid_lanes_cpu[:, :8] = 1.0
    sigmoid_lanes = sigmoid_lanes_cpu.npu()

    out_pto = torch.empty_like(value)
    out_ref = torch.empty_like(value)

    def pto_fn():
        engram_gate_project_consume(
            key, hidden, value, key_gamma, hidden_gamma, sigmoid_lanes, out_pto
        )

    def cann_fn():
        key_norm = torch_npu.npu_rms_norm(key, key_gamma, epsilon=EPS)[0]
        hidden_norm = torch_npu.npu_rms_norm(
            hidden, hidden_gamma, epsilon=EPS
        )[0]
        score = (key_norm.float() * hidden_norm.float()).sum(
            dim=-1, keepdim=True
        ) * INV_SQRT_H
        signed_root = torch.sign(score) * torch.sqrt(torch.abs(score))
        gate = torch.sigmoid(signed_root)
        out_ref.copy_(value * gate)

    def check_fn():
        pto_fn()
        cann_fn()
        maxdiff = (out_pto.float() - out_ref.float()).abs().max().item()
        return maxdiff if math.isfinite(maxdiff) else float("inf")

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=TOL)
