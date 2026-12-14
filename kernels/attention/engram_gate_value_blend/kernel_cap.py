import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""kernel_cap.py — Engram gate/value blend, FULL_DECODE_ONLY, T=24.

数值契约：双路带权 RMSNorm 输出 BF16；点积的乘法和归约均为 FP32，
沿 H 求和后乘 H**-0.5；FP32 sigmoid 的结果转 BF16，再缩放 BF16 value。
题面未指定 gate 公式和舍入点，本候选显式采用上述契约。如果生产 gate
包含 signed-sqrt 等变换，或在 FP32 中缩放 value，不能用本脚本结果替代
生产对拍。

PTO 将完整链放入一个 JIT 函数。是否消除中间张量、是否可捕获以及
是否快于 CANN，均以目标镜像上的编译和 replay 实测为准。
"""

import math

import torch
import torch_npu
import pypto

import cap_bench_lib

T, H = 24, 5120
EPS = 1e-6
DOT_SCALE = H ** -0.5
TOL = 0.015625


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def engram_gate_value_blend(
    key: pypto.Tensor((T, H), pypto.DT_BF16),
    hidden: pypto.Tensor((T, H), pypto.DT_BF16),
    key_weight: pypto.Tensor((H,), pypto.DT_BF16),
    hidden_weight: pypto.Tensor((H,), pypto.DT_BF16),
    value: pypto.Tensor((T, H), pypto.DT_BF16),
    gate_selector: pypto.Tensor((T, 2), pypto.DT_FP32),
    output: pypto.Tensor((T, H), pypto.DT_BF16),
):
    pypto.set_vec_tile_shapes(1, 5120)
    key_norm = pypto.rms_norm(key, key_weight, epsilon=EPS)
    hidden_norm = pypto.rms_norm(hidden, hidden_weight, epsilon=EPS)
    key_fp32 = pypto.cast(key_norm, pypto.DT_FP32)
    hidden_fp32 = pypto.cast(hidden_norm, pypto.DT_FP32)
    products = pypto.mul(key_fp32, hidden_fp32)
    dot = pypto.sum(products, dim=-1, keepdim=True)
    score = pypto.mul(dot, DOT_SCALE)

    pypto.set_vec_tile_shapes(1, 2)
    logits = pypto.mul(gate_selector, score)
    probs = pypto.softmax(logits, dim=-1)
    gate_fp32 = pypto.sum(
        pypto.mul(probs, gate_selector), dim=-1, keepdim=True
    )
    gate = pypto.cast(gate_fp32, pypto.DT_BF16)

    pypto.set_vec_tile_shapes(1, 5120)
    output[:] = pypto.mul(value, gate)


def build():
    """常驻 selector 的每行是 [0, 1]，只编码 sigmoid 的恒等式。

    softmax([0, score])[1] = sigmoid(score)。selector 与输入数据无关，
    归一化、打分、门控及 value 缩放仍全部在各自计时闭包内执行。
    """
    torch.npu.set_device(0)
    torch.manual_seed(0)
    device = torch.device("npu:0")
    dtype = torch.bfloat16

    key = torch.randn((T, H), device=device, dtype=dtype)
    hidden = torch.randn_like(key)
    value = torch.randn_like(key)
    key_weight = torch.randn((H,), device=device, dtype=dtype)
    hidden_weight = torch.randn_like(key_weight)
    gate_selector = torch.zeros((T, 2), device=device, dtype=torch.float32)
    gate_selector[:, 1].fill_(1.0)
    out_pto = torch.empty_like(value)
    out_cann = torch.empty_like(value)

    def pto_fn():
        engram_gate_value_blend(
            key, hidden, key_weight, hidden_weight, value, gate_selector, out_pto
        )

    def cann_fn():
        key_norm, _ = torch_npu.npu_rms_norm(key, key_weight, epsilon=EPS)
        hidden_norm, _ = torch_npu.npu_rms_norm(
            hidden, hidden_weight, epsilon=EPS
        )
        products = key_norm.float() * hidden_norm.float()
        score = products.sum(dim=-1, keepdim=True) * DOT_SCALE
        gate = torch.sigmoid(score).to(dtype=dtype)
        torch.mul(value, gate, out=out_cann)

    def check_fn():
        pto_fn()
        cann_fn()
        maxdiff = (out_pto.float() - out_cann.float()).abs().amax().item()
        return maxdiff if math.isfinite(maxdiff) else math.inf

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=TOL)
