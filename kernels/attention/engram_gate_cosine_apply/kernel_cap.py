import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""engram_gate_cosine_apply：FULL_DECODE_ONLY，静态 capture 档 24。

本候选绑定 [24, 64, 512] 和 sigmoid(cosine) 门函数。题面未单独给出
Engram 的局部头数及门函数细节；接入前须核对这一绑定，以及 epsilon
和舍入位置。若生产使用带 affine 的归一化、signed-sqrt 门前变换，
或在点积前对归一化结果做 BF16 舍入，不可直接替换。

Q/K/V 已由上游读出，连续 BF16；门内计算用 FP32，最终写回 BF16。
生产中将 shortconv 的持久输入绑定为 gated_value，不增加交接拷贝。
本文件只测门控段；是否可捕获、是否更快、是否达到 20 us 均待实测。
"""

import math

import torch
import torch_npu
import pypto

import cap_bench_lib


TOKENS = 24
HEADS = 64
HEAD_DIM = 512
ROWS = TOKENS * HEADS
SHAPE = (TOKENS, HEADS, HEAD_DIM)
EPS = 1e-6
SUM_EPS = HEAD_DIM * EPS
INV_HEAD_DIM = 1.0 / HEAD_DIM
TOL = 0.015625


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def engram_gate_cosine_apply(
    query: pypto.Tensor((TOKENS, HEADS, HEAD_DIM), pypto.DT_BF16),
    key: pypto.Tensor((TOKENS, HEADS, HEAD_DIM), pypto.DT_BF16),
    value: pypto.Tensor((TOKENS, HEADS, HEAD_DIM), pypto.DT_BF16),
    gate_basis: pypto.Tensor((ROWS, 2), pypto.DT_FP32),
    gated_value: pypto.Tensor((TOKENS, HEADS, HEAD_DIM), pypto.DT_BF16),
):
    pypto.set_vec_tile_shapes(8, 512)

    query_fp32 = pypto.cast(pypto.reshape(query, (ROWS, HEAD_DIM)), pypto.DT_FP32)
    key_fp32 = pypto.cast(pypto.reshape(key, (ROWS, HEAD_DIM)), pypto.DT_FP32)

    query_sqsum = pypto.sum(pypto.mul(query_fp32, query_fp32), -1, True)
    key_sqsum = pypto.sum(pypto.mul(key_fp32, key_fp32), -1, True)
    dot = pypto.sum(pypto.mul(query_fp32, key_fp32), -1, True)

    query_inv = pypto.rsqrt(pypto.add(query_sqsum, SUM_EPS))
    key_inv = pypto.rsqrt(pypto.add(key_sqsum, SUM_EPS))
    cosine = pypto.mul(pypto.mul(dot, query_inv), key_inv)

    gate_logits = pypto.mul(gate_basis, cosine)
    gate_probs = pypto.softmax(gate_logits, -1)
    gate = pypto.sum(pypto.mul(gate_probs, gate_basis), -1, True)

    value_fp32 = pypto.cast(pypto.reshape(value, (ROWS, HEAD_DIM)), pypto.DT_FP32)
    scaled_value = pypto.cast(pypto.mul(value_fp32, gate), pypto.DT_BF16)
    gated_value[:] = pypto.reshape(scaled_value, (TOKENS, HEADS, HEAD_DIM))


def build():
    """两条路径在计时区内都完成归一化、门函数和值缩放。

    PTO 用固定 [0, 1] 基向量取 softmax([0, cosine]) 的第二项，
    等价于 sigmoid(cosine)。基向量不依赖 replay 输入。
    CANN 将点积后的 1/D 合进 key 侧 RMSNorm 的 gamma：
    两路 RMSNorm 的 dot 除以 D，等价于 PTO 的平方和公式。
    """
    torch.npu.set_device(0)
    torch.manual_seed(0)

    query = torch.randn(SHAPE, dtype=torch.bfloat16).npu()
    key = torch.randn(SHAPE, dtype=torch.bfloat16).npu()
    value = torch.randn(SHAPE, dtype=torch.bfloat16).npu()

    query[0, 0].zero_()
    key[0, 1].zero_()
    key[0, 2].copy_(query[0, 2])
    key[0, 3].copy_(-query[0, 3])
    query[0, 4].fill_(5e-4)
    key[0, 4].fill_(5e-4)

    gate_basis = torch.tensor([[0.0, 1.0]], dtype=torch.float32).repeat(ROWS, 1).npu()
    query_gamma = torch.ones(HEAD_DIM, dtype=torch.float32).npu()
    key_gamma = torch.full((HEAD_DIM,), INV_HEAD_DIM, dtype=torch.float32).npu()

    out_pto = torch.empty_like(value)
    out_cann = torch.empty_like(value)
    cann_scaled_fp32 = torch.empty(SHAPE, dtype=torch.float32, device=value.device)

    def pto_fn():
        engram_gate_cosine_apply(query, key, value, gate_basis, out_pto)

    def cann_fn():
        query_norm, _ = torch_npu.npu_rms_norm(
            query.float(), query_gamma, epsilon=EPS
        )
        key_norm, _ = torch_npu.npu_rms_norm(
            key.float(), key_gamma, epsilon=EPS
        )
        cosine = torch.sum(query_norm * key_norm, dim=-1, keepdim=True)
        gate = torch.sigmoid(cosine)
        torch.mul(value.float(), gate, out=cann_scaled_fp32)
        out_cann.copy_(cann_scaled_fp32)

    def check_fn():
        out_pto.fill_(float("nan"))
        out_cann.fill_(float("nan"))
        pto_fn()
        cann_fn()
        maxdiff = (out_pto.float() - out_cann.float()).abs().amax().item()
        return maxdiff if math.isfinite(maxdiff) else float("inf")

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=TOL)
