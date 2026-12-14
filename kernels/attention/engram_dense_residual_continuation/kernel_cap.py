import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""engram_dense_residual_continuation — FULL_DECODE_ONLY replay 候选。

运行：
  ENGRAM_T=6  python kernel_cap.py
  ENGRAM_T=24 python kernel_cap.py
  ENGRAM_T=96 python kernel_cap.py

设置 ENGRAM_BASELINE=split 可在同一边界测本文件的两段 PTO 对照。
每次进程只编译一个静态档位，且只由 harness 输出一行 CAP_BENCH。

题面未提供两根的源码或 ABI。本文件采用以下显式契约，不声称是
V4.1 的已核实生产公式；挂接前须逐项核对实际根的公式和舍入点：

  s        = sum_fp32(Q * K, axis=-1) / sqrt(5120)
  G        = bf16(fp32(V) * sigmoid(s))
  C        = (fp32(G) * W0 + fp32(H1) * W1) + fp32(H2) * W2
  Out      = bf16(fp32(R) + (fp32(G) + C))

Q/K/V 为入口已有的连续行，门控分数在计时区内求得。H1/H2 是
同一请求的 -1/-2 固定偏移历史门控行，不是对 batch 行号做平移；
缺历史的行按入口契约置零。所有捕获行均参与计算，无动态压缩。
若实际根还包含投影、归一化、卷积激活或历史写入，不可把它们
挪到 build() 来匹配本文件：应把真实计算纳入三条路径再比较。

融合路径保留 G 的 BF16 舍入，但不绑定 G 的 GM 输出；是否仍有
spill 或内部物化须查设备 trace。split 是同公式的物化对照，不是
题面列出的两个真实根。生产准入仍须以真实根串接同图 replay 为准：
capturable=1、快于 CANN、不慢于真实根串接；6/24/96 档的暂定
筛选线分别为 15/25/50 us。此文件不预报延迟或胜负。
"""

import math
import os

import torch
import torch_npu
import pypto

import cap_bench_lib


T = int(os.environ.get("ENGRAM_T", "24"))
H = 5120
SCORE_SCALE = 1.0 / math.sqrt(H)
BASELINE = os.environ.get("ENGRAM_BASELINE", "cann")
TOL = 0.0078125

if T not in (6, 24, 96):
    raise ValueError("ENGRAM_T must be 6, 24, or 96")
if BASELINE not in ("cann", "split"):
    raise ValueError("ENGRAM_BASELINE must be cann or split")


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def continuation_p(
    query: pypto.Tensor((T, H), pypto.DT_BF16),
    key: pypto.Tensor((T, H), pypto.DT_BF16),
    value: pypto.Tensor((T, H), pypto.DT_BF16),
    halo1: pypto.Tensor((T, H), pypto.DT_BF16),
    halo2: pypto.Tensor((T, H), pypto.DT_BF16),
    weight0: pypto.Tensor((1, H), pypto.DT_FP32),
    weight1: pypto.Tensor((1, H), pypto.DT_FP32),
    weight2: pypto.Tensor((1, H), pypto.DT_FP32),
    residual: pypto.Tensor((T, H), pypto.DT_BF16),
    lanes: pypto.Tensor((1, 2), pypto.DT_FP32),
    pick: pypto.Tensor((T,), pypto.DT_INT32),
    out: pypto.Tensor((T, H), pypto.DT_BF16),
):
    pypto.set_vec_tile_shapes(2, 1280)
    pair = pypto.mul(pypto.cast(query, pypto.DT_FP32),
                     pypto.cast(key, pypto.DT_FP32))
    score = pypto.reshape(pypto.mul(pypto.sum(pair, -1), SCORE_SCALE), (T, 1))
    probs = pypto.softmax(pypto.mul(score, lanes), -1)
    gate = pypto.index_select(pypto.reshape(probs, (2 * T, 1)), 0, pick)
    gated = pypto.cast(pypto.mul(pypto.cast(value, pypto.DT_FP32), gate),
                       pypto.DT_BF16)

    current = pypto.cast(gated, pypto.DT_FP32)
    conv = pypto.add(pypto.mul(current, weight0),
                     pypto.mul(pypto.cast(halo1, pypto.DT_FP32), weight1))
    conv = pypto.add(conv, pypto.mul(pypto.cast(halo2, pypto.DT_FP32), weight2))
    result = pypto.add(pypto.cast(residual, pypto.DT_FP32), pypto.add(current, conv))
    out[:] = pypto.cast(result, pypto.DT_BF16)


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def gate_split_p(
    query: pypto.Tensor((T, H), pypto.DT_BF16),
    key: pypto.Tensor((T, H), pypto.DT_BF16),
    value: pypto.Tensor((T, H), pypto.DT_BF16),
    lanes: pypto.Tensor((1, 2), pypto.DT_FP32),
    pick: pypto.Tensor((T,), pypto.DT_INT32),
    gated_out: pypto.Tensor((T, H), pypto.DT_BF16),
):
    pypto.set_vec_tile_shapes(2, 1280)
    pair = pypto.mul(pypto.cast(query, pypto.DT_FP32),
                     pypto.cast(key, pypto.DT_FP32))
    score = pypto.reshape(pypto.mul(pypto.sum(pair, -1), SCORE_SCALE), (T, 1))
    probs = pypto.softmax(pypto.mul(score, lanes), -1)
    gate = pypto.index_select(pypto.reshape(probs, (2 * T, 1)), 0, pick)
    gated_out[:] = pypto.cast(
        pypto.mul(pypto.cast(value, pypto.DT_FP32), gate), pypto.DT_BF16
    )


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def shortconv_split_p(
    gated: pypto.Tensor((T, H), pypto.DT_BF16),
    halo1: pypto.Tensor((T, H), pypto.DT_BF16),
    halo2: pypto.Tensor((T, H), pypto.DT_BF16),
    weight0: pypto.Tensor((1, H), pypto.DT_FP32),
    weight1: pypto.Tensor((1, H), pypto.DT_FP32),
    weight2: pypto.Tensor((1, H), pypto.DT_FP32),
    residual: pypto.Tensor((T, H), pypto.DT_BF16),
    out: pypto.Tensor((T, H), pypto.DT_BF16),
):
    pypto.set_vec_tile_shapes(2, 1280)
    current = pypto.cast(gated, pypto.DT_FP32)
    conv = pypto.add(pypto.mul(current, weight0),
                     pypto.mul(pypto.cast(halo1, pypto.DT_FP32), weight1))
    conv = pypto.add(conv, pypto.mul(pypto.cast(halo2, pypto.DT_FP32), weight2))
    result = pypto.add(pypto.cast(residual, pypto.DT_FP32), pypto.add(current, conv))
    out[:] = pypto.cast(result, pypto.DT_BF16)


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)

    def rows(scale):
        return (torch.randn(T, H) * scale).to(torch.bfloat16)

    query, key, value = rows(1.0).npu(), rows(1.0).npu(), rows(0.25).npu()
    host_halo1, host_halo2 = rows(0.125), rows(0.125)
    host_halo1[0::3].zero_()
    host_halo2[0::3].zero_()
    host_halo2[1::3].zero_()
    halo1, halo2 = host_halo1.npu(), host_halo2.npu()
    residual = rows(0.25).npu()
    weight0 = (torch.randn(1, H) * 0.125).npu()
    weight1 = (torch.randn(1, H) * 0.125).npu()
    weight2 = (torch.randn(1, H) * 0.125).npu()
    lanes = torch.tensor([[1.0, 0.0]], dtype=torch.float32).npu()
    pick = torch.arange(0, 2 * T, 2, dtype=torch.int32).npu()

    out_pto = torch.empty_like(residual)
    out_cann = torch.empty_like(residual)
    out_split = torch.empty_like(residual) if BASELINE == "split" else None
    gated_split = torch.empty_like(residual) if BASELINE == "split" else None

    def pto_fn():
        continuation_p(
            query, key, value, halo1, halo2, weight0, weight1, weight2,
            residual, lanes, pick, out_pto,
        )

    def cann_fn():
        score = (query.float() * key.float()).sum(dim=-1, keepdim=True)
        gate = torch.sigmoid(score * SCORE_SCALE)
        current = (value.float() * gate).to(torch.bfloat16).float()
        conv = torch.addcmul(current * weight0, halo1.float(), weight1)
        conv = torch.addcmul(conv, halo2.float(), weight2)
        torch.add(residual.float(), current + conv, out=out_cann)

    def split_fn():
        gate_split_p(query, key, value, lanes, pick, gated_split)
        shortconv_split_p(
            gated_split, halo1, halo2, weight0, weight1, weight2,
            residual, out_split,
        )

    def check_fn():
        pto_fn()
        cann_fn()
        diff = (out_pto.float() - out_cann.float()).abs().amax()
        if BASELINE == "split":
            split_fn()
            split_diff = (out_split.float() - out_cann.float()).abs().amax()
            pair_diff = (out_pto.float() - out_split.float()).abs().amax()
            diff = torch.maximum(diff, torch.maximum(split_diff, pair_diff))
        maxdiff = diff.item()
        return maxdiff if math.isfinite(maxdiff) else math.inf

    return pto_fn, cann_fn if BASELINE == "cann" else split_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=TOL)
