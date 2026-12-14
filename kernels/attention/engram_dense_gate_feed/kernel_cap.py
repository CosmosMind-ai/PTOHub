import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""engram_dense_gate_feed: FULL_DECODE_ONLY 的投影后门控段。

CAP_T=6/24/96/192 选择静态档位，默认 192；每次运行只产生一条 CAP_BENCH。
双 RMSNorm 分项锚点依次为 11.2/13.4/23.8/24.2 us，不作为完整段的分母。
完整段从 BF16 query/key/value 开始，到写完 BF16 shortconv 输入为止。

本文件采用的门控 ABI：双 RMSNorm 输出 BF16，随后保留原逐算子 BF16
舍入点，门控为 sigmoid(sign(s) * sqrt(clamp_min(abs(s), 1e-6)))，
其中 s 是归一化后行点积除以 sqrt(5120)。接生产前应与实际模型实现核对
epsilon、clamp 和舍入点；本文件未在目标 NPU 上实测。
"""

import math
import os

import torch
import torch_npu
import pypto

import cap_bench_lib


T = int(os.environ.get("CAP_T", "192"))
if T not in (6, 24, 96, 192):
    raise ValueError("CAP_T must be one of 6, 24, 96, 192")

H = 5120
EPS = 1e-6
GATE_FLOOR = 1e-6
SIGN_DENOM_FLOOR = 1e-30
DOT_DIVISOR = math.sqrt(H)
TOL = 0.015625


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def engram_dense_gate_feed(
    query: pypto.Tensor((T, H), pypto.DT_BF16),
    key: pypto.Tensor((T, H), pypto.DT_BF16),
    value: pypto.Tensor((T, H), pypto.DT_BF16),
    query_weight: pypto.Tensor((H,), pypto.DT_BF16),
    key_weight: pypto.Tensor((H,), pypto.DT_BF16),
    sigmoid_basis: pypto.Tensor((T, 2), pypto.DT_FP32),
    shortconv_in: pypto.Tensor((T, H), pypto.DT_BF16),
):
    # 整行归约；按 6 路 FP32 buffer 估算为 120 KiB。
    pypto.set_vec_tile_shapes(1, 5120)

    query_norm = pypto.rms_norm(query, query_weight, epsilon=EPS)
    key_norm = pypto.rms_norm(key, key_weight, epsilon=EPS)

    product_fp32 = pypto.mul(
        pypto.cast(query_norm, pypto.DT_FP32),
        pypto.cast(key_norm, pypto.DT_FP32),
    )
    product_bf16 = pypto.cast(product_fp32, pypto.DT_BF16)
    dot_fp32 = pypto.sum(pypto.cast(product_bf16, pypto.DT_FP32), -1)
    dot_bf16 = pypto.cast(dot_fp32, pypto.DT_BF16)
    score_bf16 = pypto.cast(
        pypto.div(pypto.cast(dot_bf16, pypto.DT_FP32), DOT_DIVISOR),
        pypto.DT_BF16,
    )
    score = pypto.reshape(pypto.cast(score_bf16, pypto.DT_FP32), (T, 1))
    magnitude = pypto.abs(score)

    # max(a, b) = (a + b + abs(a - b)) / 2。分母保护使 sign(0) 为 0；
    # |s| < 1e-30 时的 sign 近似不改变最终 BF16 门值（均舍入到 0.5）。
    sign_denom = pypto.mul(
        pypto.add(
            pypto.add(magnitude, SIGN_DENOM_FLOOR),
            pypto.abs(pypto.sub(magnitude, SIGN_DENOM_FLOOR)),
        ),
        0.5,
    )
    sign = pypto.div(score, sign_denom)
    clamped = pypto.mul(
        pypto.add(
            pypto.add(magnitude, GATE_FLOOR),
            pypto.abs(pypto.sub(magnitude, GATE_FLOOR)),
        ),
        0.5,
    )
    root_bf16 = pypto.cast(
        pypto.reciprocal(pypto.rsqrt(clamped)), pypto.DT_BF16
    )
    signed_root_bf16 = pypto.cast(
        pypto.mul(sign, pypto.cast(root_bf16, pypto.DT_FP32)),
        pypto.DT_BF16,
    )

    # 每行 [1, 0] 是固定常量；softmax([z, 0])[0] = sigmoid(z)。
    logits = pypto.mul(
        sigmoid_basis, pypto.cast(signed_root_bf16, pypto.DT_FP32)
    )
    probs = pypto.softmax(logits, -1)
    gate_bf16 = pypto.cast(probs[:, 0:1], pypto.DT_BF16)
    shortconv_in[:] = pypto.cast(
        pypto.mul(
            pypto.cast(value, pypto.DT_FP32),
            pypto.cast(gate_bf16, pypto.DT_FP32),
        ),
        pypto.DT_BF16,
    )


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)

    query = torch.randn((T, H), dtype=torch.bfloat16).npu()
    key = torch.randn((T, H), dtype=torch.bfloat16).npu()
    value = torch.randn((T, H), dtype=torch.bfloat16).npu()
    query_weight = (1.0 + 0.125 * torch.randn(H)).to(torch.bfloat16).npu()
    key_weight = (1.0 + 0.125 * torch.randn(H)).to(torch.bfloat16).npu()

    # 同批覆盖零点、正负饱和及随机投影行；两边使用相同的持久输入。
    key[0].zero_()
    key[1].copy_(query[1])
    key[2].copy_(-query[2])

    sigmoid_basis = (
        torch.tensor([[1.0, 0.0]], dtype=torch.float32)
        .repeat(T, 1)
        .npu()
    )
    out_pto = torch.empty_like(value)
    out_cann = torch.empty_like(value)

    def pto_fn():
        engram_dense_gate_feed(
            query, key, value, query_weight, key_weight, sigmoid_basis, out_pto
        )

    def cann_fn():
        query_norm = torch_npu.npu_rms_norm(
            query, query_weight, epsilon=EPS
        )[0]
        key_norm = torch_npu.npu_rms_norm(
            key, key_weight, epsilon=EPS
        )[0]
        score = (query_norm * key_norm).sum(dim=-1, keepdim=True) / DOT_DIVISOR
        signed_root = score.sign() * score.abs().clamp_min(GATE_FLOOR).sqrt()
        gate = signed_root.sigmoid()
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
