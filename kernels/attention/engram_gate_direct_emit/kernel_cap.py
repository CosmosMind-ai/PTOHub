import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""engram_gate_direct_emit: FULL_DECODE_ONLY, 24×5120 BF16.

本测试约定 Q/K 使用无仿射 RMSNorm，epsilon=1e-6。门控为
sigmoid(sign(score) * sqrt(abs(score)))，score 为归一化后的逐行点积
除以 sqrt(5120)。中间计算用 FP32，仅将缩放后的 V 转回 BF16。
接入生产前须核对 RMSNorm 权重、舍入点和门控公式是否与此约定一致。

28 us 是待测筛选线，不是实测结果。计时和可捕获判定均由 harness 完成。
"""
import math

import cap_bench_lib
import pypto
import torch
import torch_npu

ROWS, HIDDEN = 24, 5120
EPS = 1e-6
INV_HIDDEN = 1.0 / HIDDEN
INV_SQRT_HIDDEN = 1.0 / math.sqrt(HIDDEN)
ROOT_GUARD = 1e-30
GATE_WIDTH = 16
TOL = 0.015625


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def engram_gate_direct_emit(
    query: pypto.Tensor((ROWS, HIDDEN), pypto.DT_BF16),
    key: pypto.Tensor((ROWS, HIDDEN), pypto.DT_BF16),
    value: pypto.Tensor((ROWS, HIDDEN), pypto.DT_BF16),
    gate_lanes: pypto.Tensor((1, GATE_WIDTH), pypto.DT_FP32),
    output: pypto.Tensor((ROWS, HIDDEN), pypto.DT_BF16),
):
    """将两路 RMS 缩放移到点积规约之后，不生成归一化 Q/K。"""
    pypto.set_vec_tile_shapes(1, HIDDEN)
    query_fp32 = pypto.cast(query, pypto.DT_FP32)
    key_fp32 = pypto.cast(key, pypto.DT_FP32)
    query_sq = pypto.sum(pypto.mul(query_fp32, query_fp32), -1, True)
    key_sq = pypto.sum(pypto.mul(key_fp32, key_fp32), -1, True)
    dot = pypto.sum(pypto.mul(query_fp32, key_fp32), -1, True)

    pypto.set_vec_tile_shapes(1, GATE_WIDTH)
    query_inv_rms = pypto.rsqrt(pypto.add(pypto.mul(query_sq, INV_HIDDEN), EPS))
    key_inv_rms = pypto.rsqrt(pypto.add(pypto.mul(key_sq, INV_HIDDEN), EPS))
    score = pypto.mul(
        pypto.mul(dot, pypto.mul(query_inv_rms, key_inv_rms)),
        INV_SQRT_HIDDEN,
    )
    signed_root = pypto.mul(
        score, pypto.rsqrt(pypto.add(pypto.abs(score), ROOT_GUARD))
    )
    logits = pypto.mul(signed_root, gate_lanes)
    probs = pypto.softmax(logits, -1)
    gate = pypto.sum(pypto.mul(probs, gate_lanes), -1, True)

    pypto.set_vec_tile_shapes(1, HIDDEN)
    scaled_value = pypto.mul(pypto.cast(value, pypto.DT_FP32), gate)
    output[:] = pypto.cast(scaled_value, pypto.DT_BF16)


def build():
    """绑定持久输入和输出；输出即下游读取的缓冲区。

    gate_lanes 各含 8 个 0 和 8 个 1。对 8 个打分 lane 的 softmax
    概率求和等价于 sigmoid，同时让 FP32 logits 行宽保持 64B。
    score=0 时，ROOT_GUARD 避免 0*rsqrt(0)，门仍为 0.5。
    """
    torch.npu.set_device(0)
    torch.manual_seed(0)

    query_host = torch.randn(ROWS, HIDDEN, dtype=torch.bfloat16)
    key_host = torch.randn(ROWS, HIDDEN, dtype=torch.bfloat16)
    value_host = torch.randn(ROWS, HIDDEN, dtype=torch.bfloat16)
    query_host[0].zero_()
    key_host[1].zero_()
    key_host[2].copy_(query_host[2])
    key_host[3].copy_(-query_host[3])
    query_host[4].mul_(1e-4)

    query = query_host.npu()
    key = key_host.npu()
    value = value_host.npu()
    gate_lanes = torch.tensor(
        [[0.0] * (GATE_WIDTH // 2) + [1.0] * (GATE_WIDTH // 2)],
        dtype=torch.float32,
    ).npu()
    unit_weight = torch.ones(HIDDEN, dtype=torch.float32, device=query.device)
    out_pto = torch.empty_like(value)
    out_cann = torch.empty_like(value)

    def pto_fn():
        engram_gate_direct_emit(query, key, value, gate_lanes, out_pto)

    def cann_fn():
        query_norm = torch_npu.npu_rms_norm(
            query.float(), unit_weight, epsilon=EPS
        )[0]
        key_norm = torch_npu.npu_rms_norm(
            key.float(), unit_weight, epsilon=EPS
        )[0]
        score = (query_norm * key_norm).sum(dim=-1, keepdim=True) * INV_SQRT_HIDDEN
        gate = torch.sigmoid(score.sign() * score.abs().sqrt())
        out_cann.copy_(value.float() * gate)

    def check_fn():
        pto_fn()
        cann_fn()
        maxdiff = (out_pto.float() - out_cann.float()).abs().max().item()
        return maxdiff if math.isfinite(maxdiff) else float("inf")

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=TOL)
