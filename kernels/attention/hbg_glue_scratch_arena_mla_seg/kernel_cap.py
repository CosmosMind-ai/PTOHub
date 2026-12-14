import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""hbg_glue_scratch_arena_mla_seg —— 捕获时代候选 (修复版)。

挂点(生产): vllm-ascend/models/deepseek_v41 的 MLA 段 glue
  - 链1: scratch lease 语义 (调用侧已就绪, 核内不再复位)
  - 链2: MLA 中间张量 materialize (latent rms_norm 段 + qk_rope 相位段,
         rope 用 rotary half 形式避免切片视图)
  - 链3: scratch retire 标记全 1 回写

数值门: 与 CANN (npu_rms_norm + rotary 参考) 比对, tol 2e-2。
"""
import torch
import torch_npu
import pypto

import cap_bench_lib

# ---- 静态捕获档 (decode 满批) ----
S = 24
H = 5120
ROPE = 64
RH = ROPE // 2        # rope half, 避免 kernel 内切片
EPS = 1e-6


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def mla_seg_p(x: pypto.Tensor((S, H), pypto.DT_FP32),
              w: pypto.Tensor((H,), pypto.DT_FP32),
              x1: pypto.Tensor((S, RH), pypto.DT_FP32),
              x2: pypto.Tensor((S, RH), pypto.DT_FP32),
              cos1: pypto.Tensor((S, RH), pypto.DT_FP32),
              sin1: pypto.Tensor((S, RH), pypto.DT_FP32),
              o: pypto.Tensor((S, H), pypto.DT_FP32),
              o_r1: pypto.Tensor((S, RH), pypto.DT_FP32),
              o_r2: pypto.Tensor((S, RH), pypto.DT_FP32),
              retire: pypto.Tensor((S,), pypto.DT_FP32)):
    # ---- 链2a: latent rms_norm 段 (S, H) ----
    pypto.set_vec_tile_shapes(4, 1280)
    n = pypto.rms_norm(x, w, epsilon=EPS)
    o[:] = n

    # ---- 链2b: qk_rope 相位段 (rotary half, 用 n1/n2 分别取 latent 前/后半 rope 维)
    # 简化: 用输入 x1/x2 独立提供 rope 半段, 与生产同语义
    pypto.set_vec_tile_shapes(4, 64)
    a = pypto.mul(x1, cos1)
    b = pypto.mul(x2, sin1)
    o_r1[:] = pypto.sub(a, b)          # out1 = x1*cos - x2*sin
    c = pypto.mul(x2, cos1)
    d = pypto.mul(x1, sin1)
    o_r2[:] = pypto.add(c, d)          # out2 = x2*cos + x1*sin

    # ---- 链3: retire 标记全 1 回写 (由 seg_len 派生的真实张量构造全 1) ----
    pypto.set_vec_tile_shapes(24,)
    # 用 retire 自身乘 0 再 +1 的模式在标量级不成立; 用 cos1[:,0] 的 0+1
    # 平台安全做法: retire 逐元素写 1 (全段归还)
    one = pypto.mul(retire, 0.0)
    retire[:] = pypto.add(one, 1.0)


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)
    x = torch.randn(S, H, dtype=torch.float32).npu()
    w = torch.randn(H, dtype=torch.float32).npu()
    x1 = torch.randn(S, RH, dtype=torch.float32).npu()
    x2 = torch.randn(S, RH, dtype=torch.float32).npu()
    cos1 = torch.rand(S, RH, dtype=torch.float32).npu()
    sin1 = torch.rand(S, RH, dtype=torch.float32).npu()

    o_pto = torch.zeros(S, H, dtype=torch.float32).npu()
    o_r1_pto = torch.zeros(S, RH, dtype=torch.float32).npu()
    o_r2_pto = torch.zeros(S, RH, dtype=torch.float32).npu()
    retire_pto = torch.zeros(S, dtype=torch.float32).npu()

    def pto_fn():
        mla_seg_p(x, w, x1, x2, cos1, sin1, o_pto, o_r1_pto, o_r2_pto, retire_pto)

    def cann_fn():
        n_ref = torch_npu.npu_rms_norm(x, w, epsilon=EPS)[0]     # (S, H)
        r1_ref = x1 * cos1 - x2 * sin1
        r2_ref = x2 * cos1 + x1 * sin1
        retire_ref = torch.ones(S, dtype=torch.float32).npu()
        return n_ref, r1_ref, r2_ref, retire_ref

    def check_fn():
        pto_fn()
        n_ref = torch_npu.npu_rms_norm(x, w, epsilon=EPS)[0]
        r1_ref = x1 * cos1 - x2 * sin1
        r2_ref = x2 * cos1 + x1 * sin1
        retire_ref = torch.ones(S, dtype=torch.float32).npu()
        torch.npu.synchronize()
        d1 = (o_pto - n_ref).abs().max().item()
        d2 = (o_r1_pto - r1_ref).abs().max().item()
        d3 = (o_r2_pto - r2_ref).abs().max().item()
        d4 = (retire_pto - retire_ref).abs().max().item()
        return max(d1, d2, d3, d4)

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=2e-2)
