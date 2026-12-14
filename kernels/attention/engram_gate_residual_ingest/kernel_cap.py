import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""engram_gate_residual_ingest — FULL_DECODE_ONLY replay benchmark.

运行：CAP_T=24、96 或 192；默认 96。每个进程只编译一个静态档位，
只由 cap_bench_lib.verdict 输出一条 CAP_BENCH。

接线契约：Q/K 已处于生产门控所用的归一化空间，V 是既有投影输出。
本候选采用 Engram signed-sqrt 门控：FP32 行点积 / sqrt(5120)，再做
signed-sqrt（幅值下限 1e-6）及 sigmoid。加权和残差相加均在 FP32
完成，只在写入下游 BF16 输出时舍入。

residual 必须是该接线点已有的操作数。如果生产 shortconv 消费本次
g*V，且其结果必须先参与 residual 相加，则不能把本单核跨过
shortconv 挂载；必须保留原有依赖。本文件不模拟 shortconv，不把其
计算预搬出计时区，也不将本段 replay 数字当成整条 Engram 链路耗时。
同理，如果归一化或 g*V 的 BF16 舍入原本发生在本段内，需先对齐
生产边界，不能以更改计算或舍入顺序换取过门。
"""

import os

import torch
import torch_npu
import pypto

import cap_bench_lib


T = int(os.environ.get("CAP_T", "96"))
if T not in (24, 96, 192):
    raise ValueError("CAP_T must be 24, 96, or 192")

H = 5120
DOT_SCALE = H ** -0.5
MAG_FLOOR = 1.0e-6
SIGN_GUARD = 1.0e-20
TOL = 0.03125


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def gate_residual_pto(
    query: pypto.Tensor((T, H), pypto.DT_BF16),
    key: pypto.Tensor((T, H), pypto.DT_BF16),
    value: pypto.Tensor((T, H), pypto.DT_BF16),
    residual: pypto.Tensor((T, H), pypto.DT_BF16),
    sigmoid_basis: pypto.Tensor((T, 2), pypto.DT_FP32),
    output: pypto.Tensor((T, H), pypto.DT_BF16),
):
    pypto.set_vec_tile_shapes(1, 5120)

    query_fp32 = pypto.cast(query, pypto.DT_FP32)
    key_fp32 = pypto.cast(key, pypto.DT_FP32)
    dot = pypto.sum(pypto.mul(query_fp32, key_fp32), -1)
    score = pypto.mul(pypto.reshape(dot, [T, 1]), DOT_SCALE)

    magnitude = pypto.abs(score)
    delta = pypto.sub(magnitude, MAG_FLOOR)
    floored = pypto.add(
        pypto.mul(pypto.add(delta, pypto.abs(delta)), 0.5), MAG_FLOOR
    )
    sign = pypto.div(score, pypto.add(magnitude, SIGN_GUARD))
    root = pypto.mul(floored, pypto.rsqrt(floored))
    signed_root = pypto.mul(sign, root)

    logits = pypto.mul(sigmoid_basis, signed_root)
    probabilities = pypto.softmax(logits, -1)
    gate = probabilities[:, 0:1]

    weighted = pypto.mul(pypto.cast(value, pypto.DT_FP32), gate)
    merged = pypto.add(pypto.cast(residual, pypto.DT_FP32), weighted)
    output[:] = pypto.cast(merged, pypto.DT_BF16)


def build():
    """创建持久 I/O；两个计时闭包均只提交一次设备计算。"""
    torch.npu.set_device(0)
    torch.manual_seed(0)
    device = torch.device("npu:0")
    shape = (T, H)

    query = torch.randn(shape, device=device, dtype=torch.bfloat16)
    key = torch.randn_like(query)
    value = torch.randn_like(query)
    residual = torch.randn_like(query)
    out_pto = torch.empty_like(residual)
    out_ref = torch.empty_like(residual)

    sigmoid_basis = torch.zeros((T, 2), device=device, dtype=torch.float32)
    sigmoid_basis[:, 0].fill_(1.0)

    def pto_fn():
        gate_residual_pto(query, key, value, residual, sigmoid_basis, out_pto)

    def cann_fn():
        score = (query.float() * key.float()).sum(dim=-1, keepdim=True)
        score = score * DOT_SCALE
        signed_root = score.sign() * score.abs().clamp_min(MAG_FLOOR).sqrt()
        gate = signed_root.sigmoid()
        merged = torch.addcmul(residual.float(), value.float(), gate)
        out_ref.copy_(merged)

    def check_fn():
        pto_fn()
        cann_fn()
        diff = (out_pto.float() - out_ref.float()).abs()
        diff = torch.nan_to_num(
            diff, nan=float("inf"), posinf=float("inf"), neginf=float("inf")
        )
        return diff.max().item()

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=TOL)
