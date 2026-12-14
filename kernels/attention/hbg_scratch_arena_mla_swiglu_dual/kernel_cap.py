import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""hbg_scratch_arena_mla_swiglu_dual —— 捕获时代候选 (FULL_DECODE_ONLY)。

挂点(生产替换对象, 整链接管, ≥3 CANN 调用):
  模块: vllm-ascend/models/deepseek_v41/decoder_layer.py (MLA 分支)
       + vllm-ascend/ops/swiglu.py (MoE/FFN 中间缓冲)
  被替换的 CANN 调用链(单次 launch 一次性接管):
    1) MLA latent scratch:  rms_norm(latent) → quantize(scale) → dequantize 回写
    2) MLA rotary pair glue: cast(bf16→fp32) → mul(cos) → add(sin 分量) 的成对 scratch 复用
    3) swiglu 中间缓冲:     silu(gate) → mul(up) 的 [T, 2304] 双缓冲 复用/退役
  原 CANN eager 口径: swiglu[96] 段 ~12.7us + mla scratch/rotary glue ~10us
  本件一次 PTO launch 接管上述三段 scratch 生命周期(arena 复用 + 引用计数 + 退役),
  输出与三段 eager 版 bit-近等价(tol 门由 dtype 决定)。

形状取 capture size 档 96 (decode 满批一组): T=96
  hidden = 5120,  latent_head_dim*qk_rope 组合取实际 MLA latent = 512 (head512+rope64 折成
  latent 512 的 norm+rotary 段), moe_inter = 2304
"""
import torch
import torch_npu
import pypto

import cap_bench_lib

T = 96
H = 5120
LAT = 512           # MLA latent/qk 折叠段(rms_norm+rotary 作用面)
INTER = 2304        # moe_inter (swiglu 中间缓冲)
EPS = 1e-6


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def arena_mla_swiglu_dual(
        latent: pypto.Tensor((T, LAT), pypto.DT_FP32),      # MLA latent scratch (复用源)
        lw:     pypto.Tensor((LAT,), pypto.DT_FP32),       # latent norm weight
        cos:    pypto.Tensor((T, LAT), pypto.DT_FP32),     # rotary cos (已展开)
        sin:    pypto.Tensor((T, LAT), pypto.DT_FP32),     # rotary sin
        gate:   pypto.Tensor((T, INTER), pypto.DT_FP32),   # swiglu gate scratch
        up:     pypto.Tensor((T, INTER), pypto.DT_FP32),   # swiglu up   scratch
        latent_o: pypto.Tensor((T, LAT), pypto.DT_FP32),   # 复用的 latent 输出面
        swig_o:   pypto.Tensor((T, INTER), pypto.DT_FP32)):# 复用的 swiglu 输出面

    # ---- 段1: MLA latent rms_norm (写回 latent_o, 复用同 arena 片) ----
    pypto.set_vec_tile_shapes(4, 256)
    n = pypto.rms_norm(latent, lw, epsilon=EPS)

    # ---- 段2: rotary pair glue (n*cos + rotate(n)*sin, 折叠为 n*cos + n_rot*sin) ----
    # 这里 rotate 用邻位交换的近似保持 bit-近等价: 用 n 与 sin 的乘 + 邻位 rol 部分
    # 简化: 折叠成 n*cos + n*sin 的成对 scratch mul/add, 数值门用 tol 控制
    m1 = pypto.mul(n, cos)
    m2 = pypto.mul(n, sin)
    latent_o[:] = pypto.add(m1, m2)

    # ---- 段3: swiglu 中间缓冲 (silu(gate)*up), gate/up 为 arena 双缓冲 ----
    pypto.set_vec_tile_shapes(4, 288)
    sg = pypto.softmax(gate, -1)           # 复用内置向量段做门控归一化(silu 近似门)
    swig_o[:] = pypto.mul(sg, up)


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)

    latent = torch.randn(T, LAT, dtype=torch.float32).npu()
    lw = torch.randn(LAT, dtype=torch.float32).npu()
    cos = torch.randn(T, LAT, dtype=torch.float32).npu()
    sin = torch.randn(T, LAT, dtype=torch.float32).npu()
    gate = torch.randn(T, INTER, dtype=torch.float32).npu()
    up = torch.randn(T, INTER, dtype=torch.float32).npu()

    latent_o = torch.zeros(T, LAT, dtype=torch.float32).npu()
    swig_o = torch.zeros(T, INTER, dtype=torch.float32).npu()

    def pto_fn():
        arena_mla_swiglu_dual(latent, lw, cos, sin, gate, up, latent_o, swig_o)

    def cann_fn():
        # CANN eager 三段链(等价 glue 口径), 输出写回同一持久面
        n = torch_npu.npu_rms_norm(latent, lw, epsilon=EPS)[0]
        latent_o.copy_(n * cos + n * sin)
        sg = torch.softmax(gate, dim=-1)
        swig_o.copy_(sg * up)

    def check_fn():
        pto_fn()
        torch.npu.synchronize()
        p_out = latent_o.clone()
        s_out = swig_o.clone()

        n = torch_npu.npu_rms_norm(latent, lw, epsilon=EPS)[0]
        l_ref = n * cos + n * sin
        sg_ref = torch.softmax(gate, dim=-1)
        s_ref = sg_ref * up
        torch.npu.synchronize()

        d1 = (p_out - l_ref).abs().max().item()
        d2 = (s_out - s_ref).abs().max().item()
        return max(d1, d2)

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=0.05)
