import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""engram_gate_norm_dot_blend: FULL_DECODE_ONLY 捕获候选。

用 ENGRAM_CAP_T=6/24/96/192 分档运行；每个进程只编译一个静态形状，
默认 192。输入是已就绪的 Q/K/V，不计查表、投影或短卷积本身。
输出槽就是 engram_shortconv_residual 的输入槽，不需要桥接拷贝。

本候选显式采用以下数值契约：Q/K 分别做带权 RMSNorm，结果落 BF16；
行点积和门函数用 FP32；门转 BF16 后乘 V，输出 BF16。
门函数为 sigmoid(sign(s) * sqrt(max(abs(s), 1e-6)))，
其中 s = dot(q_norm, k_norm) / sqrt(5120)。上线前须与生产实现核对
epsilon、门函数和舍入点；本文件的 CANN 对照不替代该核对。

只由 cap_bench_lib.verdict 报告捕获 replay 结果。22 us 是待验证的
全段准入线，不是实测值；各档须先过数值门和捕获门，再比较设备时间。
"""

import math
import os

import torch
import torch_npu
import pypto

import cap_bench_lib


T = int(os.environ.get("ENGRAM_CAP_T", "192"))
if T not in (6, 24, 96, 192):
    raise ValueError("ENGRAM_CAP_T must be one of 6, 24, 96, 192")

H = 5120
RMS_EPS = 1e-6
GATE_EPS = 1e-6
FP32_MIN_NORMAL = 2.0 ** -126
INV_SQRT_H = 1.0 / math.sqrt(H)
TOL = 0.02


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def engram_gate_p(
    query: pypto.Tensor((T, H), pypto.DT_BF16),
    key: pypto.Tensor((T, H), pypto.DT_BF16),
    value: pypto.Tensor((T, H), pypto.DT_BF16),
    query_weight: pypto.Tensor((H,), pypto.DT_BF16),
    key_weight: pypto.Tensor((H,), pypto.DT_BF16),
    selector: pypto.Tensor((T, 2), pypto.DT_FP32),
    conv_input: pypto.Tensor((T, H), pypto.DT_BF16),
):
    """整行向量 tile；六个 FP32 tile 合计 120 KiB，实际峰值看编译报告。"""
    pypto.set_vec_tile_shapes(1, 5120)

    query_norm = pypto.rms_norm(query, query_weight, epsilon=RMS_EPS)
    key_norm = pypto.rms_norm(key, key_weight, epsilon=RMS_EPS)
    products = pypto.mul(
        pypto.cast(query_norm, pypto.DT_FP32),
        pypto.cast(key_norm, pypto.DT_FP32),
    )
    score = pypto.mul(pypto.sum(products, -1, True), INV_SQRT_H)
    magnitude = pypto.abs(score)

    root_gap = pypto.mul(pypto.sub(magnitude, GATE_EPS), -1.0)
    root_arg = pypto.add(
        magnitude, pypto.mul(pypto.add(root_gap, pypto.abs(root_gap)), 0.5)
    )
    sign_gap = pypto.mul(pypto.sub(magnitude, FP32_MIN_NORMAL), -1.0)
    sign_arg = pypto.add(
        magnitude, pypto.mul(pypto.add(sign_gap, pypto.abs(sign_gap)), 0.5)
    )
    score_sign = pypto.div(score, sign_arg)
    signed_root = pypto.mul(
        score_sign, pypto.mul(root_arg, pypto.rsqrt(root_arg))
    )

    logits = pypto.mul(selector, signed_root)
    probs = pypto.softmax(logits, -1)
    gate_fp32 = pypto.sum(pypto.mul(probs, selector), -1, True)
    gate_bf16 = pypto.cast(gate_fp32, pypto.DT_BF16)
    gated_value = pypto.mul(
        pypto.cast(value, pypto.DT_FP32),
        pypto.cast(gate_bf16, pypto.DT_FP32),
    )
    conv_input[:] = pypto.cast(gated_value, pypto.DT_BF16)


def build():
    """构造同一组驻留输入上的 PTO/CANN 单次调用，以及捕获外数值检查。"""
    torch.npu.set_device(0)
    torch.manual_seed(0)
    device = torch.device("npu:0")
    dtype = torch.bfloat16

    query = torch.randn(T, H, dtype=dtype).to(device)
    key = torch.randn(T, H, dtype=dtype).to(device)
    value = torch.randn(T, H, dtype=dtype).to(device)
    query_weight = (1.0 + 0.1 * torch.randn(H)).to(device=device, dtype=dtype)
    key_weight = (1.0 + 0.1 * torch.randn(H)).to(device=device, dtype=dtype)

    selector = torch.tensor([[0.0, 1.0]] * T, dtype=torch.float32).to(device)
    conv_input_pto = torch.empty_like(value)
    conv_input_cann = torch.empty_like(value)

    def pto_fn():
        engram_gate_p(
            query, key, value, query_weight, key_weight, selector, conv_input_pto
        )

    def cann_fn():
        query_norm = torch_npu.npu_rms_norm(query, query_weight, epsilon=RMS_EPS)[0]
        key_norm = torch_npu.npu_rms_norm(key, key_weight, epsilon=RMS_EPS)[0]
        score = (query_norm.float() * key_norm.float()).sum(-1, keepdim=True)
        score = score * INV_SQRT_H
        signed_root = score.sign() * score.abs().clamp_min(GATE_EPS).sqrt()
        gate = signed_root.sigmoid().to(dtype)
        torch.mul(value, gate, out=conv_input_cann)

    def maxdiff_once():
        pto_fn()
        cann_fn()
        diff = (conv_input_pto.float() - conv_input_cann.float()).abs().max().item()
        return diff if math.isfinite(diff) else math.inf

    def check_fn():
        """检查随机输入，以及零分数、近零正负分数和大正负分数。"""
        random_diff = maxdiff_once()
        saved_query = query[:5].clone()
        saved_key = key[:5].clone()
        try:
            query[:5].zero_()
            key[:5].zero_()
            query[1:5, 1].fill_(1.0)
            key[1:3, 0].fill_(1.0)
            key[1, 1].fill_(2.0 ** -28)
            key[2, 1].fill_(-(2.0 ** -28))
            key[3, 1].fill_(1.0)
            key[4, 1].fill_(-1.0)
            edge_diff = maxdiff_once()
        finally:
            query[:5].copy_(saved_query)
            key[:5].copy_(saved_key)
        return max(random_diff, edge_diff)

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=TOL)
