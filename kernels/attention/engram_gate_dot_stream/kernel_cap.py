import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""kernel_cap.py — engram_gate_dot_stream，FULL_DECODE_ONLY，96 × 5120。

本候选的门控契约假设为：
  score = sum(fp32(RMS_h(hidden)) * fp32(RMS_k(key))) / sqrt(5120)
  gate  = sigmoid(sign(score) * sqrt(clamp_min(abs(score), 1e-6)))
  out   = value * bf16(gate)

RMS_h、RMS_k 各用自己的权重，输出 BF16。生产接入前须核对基线的
epsilon、signed-sqrt 零点处理和 cast 位置；题面没有给出这些细节。
两条路径共用捕获图内的原生非线性，不在 PTO 中近似 sigmoid。
计时边界从连续 hidden/key/value 到 shortconv 的持久 BF16 输入。
"""
import torch
import torch_npu
import pypto

import cap_bench_lib


TOKENS = 96
WIDTH = 5120
RMS_EPS = 1e-6
ROOT_FLOOR = 1e-6
DOT_SCALE = WIDTH ** -0.5


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def norm_dot(
    hidden: pypto.Tensor((TOKENS, WIDTH), pypto.DT_BF16),
    key: pypto.Tensor((TOKENS, WIDTH), pypto.DT_BF16),
    hidden_weight: pypto.Tensor((WIDTH,), pypto.DT_BF16),
    key_weight: pypto.Tensor((WIDTH,), pypto.DT_BF16),
    score: pypto.Tensor((TOKENS, 1), pypto.DT_FP32),
):
    pypto.set_vec_tile_shapes(1, 5120)
    hidden_norm = pypto.rms_norm(hidden, hidden_weight, epsilon=RMS_EPS)
    key_norm = pypto.rms_norm(key, key_weight, epsilon=RMS_EPS)
    product = pypto.mul(
        pypto.cast(hidden_norm, pypto.DT_FP32),
        pypto.cast(key_norm, pypto.DT_FP32),
    )
    row_dot = pypto.reshape(pypto.sum(product, -1), (TOKENS, 1))
    score[:] = pypto.mul(row_dot, DOT_SCALE)


def apply_gate(score, sign_buf, gate_buf, value, output):
    torch.sign(score, out=sign_buf)
    score.abs_().clamp_min_(ROOT_FLOOR).sqrt_().mul_(sign_buf).sigmoid_()
    gate_buf.copy_(score)
    torch.mul(value, gate_buf, out=output)


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)
    device = torch.device("npu:0")
    shape = (TOKENS, WIDTH)
    row_shape = (TOKENS, 1)
    bf16 = torch.bfloat16

    hidden = torch.randn(shape, dtype=bf16, device=device)
    key = torch.randn_like(hidden)
    value = torch.randn_like(hidden)
    hidden_weight = torch.empty(WIDTH, dtype=bf16, device=device).uniform_(0.8, 1.2)
    key_weight = torch.empty_like(hidden_weight).uniform_(0.8, 1.2)

    key[0].zero_()
    key[1].copy_(hidden[1])
    key[2].copy_(hidden[2]).neg_()

    pto_score = torch.empty(row_shape, dtype=torch.float32, device=device)
    ref_score = torch.empty_like(pto_score)
    pto_sign = torch.empty_like(pto_score)
    ref_sign = torch.empty_like(ref_score)
    pto_gate = torch.empty(row_shape, dtype=bf16, device=device)
    ref_gate = torch.empty_like(pto_gate)
    pto_output = torch.empty_like(value)
    ref_output = torch.empty_like(value)

    def pto_fn():
        norm_dot(hidden, key, hidden_weight, key_weight, pto_score)
        apply_gate(pto_score, pto_sign, pto_gate, value, pto_output)

    def cann_fn():
        hidden_norm = torch_npu.npu_rms_norm(hidden, hidden_weight, epsilon=RMS_EPS)[0]
        key_norm = torch_npu.npu_rms_norm(key, key_weight, epsilon=RMS_EPS)[0]
        product = torch.mul(hidden_norm.float(), key_norm.float())
        torch.sum(product, dim=-1, keepdim=True, out=ref_score)
        ref_score.mul_(DOT_SCALE)
        apply_gate(ref_score, ref_sign, ref_gate, value, ref_output)

    def check_fn():
        pto_fn()
        cann_fn()
        maxdiff = (pto_output.float() - ref_output.float()).abs().amax()
        torch.npu.synchronize()
        return maxdiff.item()

    return pto_fn, cann_fn, check_fn


def main():
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=0.02)


if __name__ == "__main__":
    main()
