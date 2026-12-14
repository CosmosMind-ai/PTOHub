import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""MLA latent norm + rotary pair apply + direct-store —— 捕获时代 PTO 候选 (修复版)。

关键修复: PyPTO 前端不支持 stride>1 的静态切片 (step must be 1 or None),
因此把 rotary 从 "交错 (even,odd) pair" 改为 "头尾分半 pair":
  half1 = x[:, 0:HALF_R], half2 = x[:, HALF_R:R]
  y1 = half1*c - half2*s,  y2 = half2*c + half1*s
两个切片 step=1, 前端可解析; 数学等价于标准 rotate-half RoPE。
融合语义不变: norm -> rope apply -> 目的直存, 单段 launch。
形状: T=192, D=512, R=64 (rope 维), HALF_R=32。
"""
import torch
import torch_npu
import pypto

import cap_bench_lib

T = 192
D = 512
R = 64
HALF_R = R // 2
EPS = 1e-6


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def mla_latent_norm_rope_store(
        x: pypto.Tensor((T, D), pypto.DT_BF16),
        w: pypto.Tensor((D,), pypto.DT_BF16),
        cos: pypto.Tensor((T, HALF_R), pypto.DT_BF16),
        sin: pypto.Tensor((T, HALF_R), pypto.DT_BF16),
        o: pypto.Tensor((T, D), pypto.DT_BF16)):
    # -------- 1) latent RMS norm (整行 D) --------
    pypto.set_vec_tile_shapes(4, 128)
    n = pypto.rms_norm(x, w, epsilon=EPS)      # (T, D)

    # -------- 2) rotary pair apply (头尾分半, step=1 切片) --------
    half1 = n[:, 0:HALF_R]                     # (T, HALF_R)
    half2 = n[:, HALF_R:R]                     # (T, HALF_R)

    h1f = pypto.cast(half1, pypto.DT_FP32)
    h2f = pypto.cast(half2, pypto.DT_FP32)
    c_f = pypto.cast(cos, pypto.DT_FP32)
    s_f = pypto.cast(sin, pypto.DT_FP32)

    y1 = pypto.sub(pypto.mul(h1f, c_f), pypto.mul(h2f, s_f))
    y2 = pypto.add(pypto.mul(h2f, c_f), pypto.mul(h1f, s_f))

    y1b = pypto.cast(y1, pypto.DT_BF16)
    y2b = pypto.cast(y2, pypto.DT_BF16)

    # -------- 3) 目的直存 --------
    o[:, 0:HALF_R] = y1b
    o[:, HALF_R:R] = y2b
    o[:, R:D] = n[:, R:D]


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)
    x = torch.randn(T, D, dtype=torch.bfloat16).npu()
    w = torch.randn(D, dtype=torch.bfloat16).npu()
    cos = torch.rand(T, HALF_R, dtype=torch.bfloat16).npu() * 2 - 1
    sin = torch.rand(T, HALF_R, dtype=torch.bfloat16).npu() * 2 - 1
    o_pto = torch.zeros(T, D, dtype=torch.bfloat16).npu()
    o_ref = torch.zeros(T, D, dtype=torch.bfloat16).npu()

    def pto_fn():
        mla_latent_norm_rope_store(x, w, cos, sin, o_pto)

    def cann_fn():
        # 三段 CANN: rms_norm -> rope(头尾分半) -> direct store
        n, _ = torch_npu.npu_rms_norm(x, w, epsilon=EPS)
        n32 = n.float()
        half1 = n32[:, 0:HALF_R]
        half2 = n32[:, HALF_R:R]
        c = cos.float()
        s = sin.float()
        y1 = half1 * c - half2 * s
        y2 = half2 * c + half1 * s
        ref = n.clone()
        ref[:, 0:HALF_R] = y1.to(torch.bfloat16)
        ref[:, HALF_R:R] = y2.to(torch.bfloat16)
        o_ref.copy_(ref)

    def check_fn():
        pto_fn()
        cann_fn()
        torch.npu.synchronize()
        return (o_pto.float() - o_ref.float()).abs().max().item()

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=0.06)
