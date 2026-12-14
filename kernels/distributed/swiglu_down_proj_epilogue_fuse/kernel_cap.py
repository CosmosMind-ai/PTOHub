import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""MoE 专家 GEMM epilogue 段捕获候选: swiglu + 残差加 + 缩放 + cast 融合。

挂点(生产): vllm-ascend/models/deepseek_v41/moe.py 专家分支 forward 后处理 —
  替换 CANN 链: npu_swiglu -> add(residual) -> mul(1/sqrt2 常标) -> cast bf16,
  该链在捕获区里是多个独立 CANN launch, 一次 PTO 核接管。
方向: moe_inter=2304, T 取 capture 档 96 (32 seq x 3 tok), 静态形状。

【与上一版的差异 —— 真机失败修复】
  真机报错: `capacity == 1 / Shape size not match` 于 reshape(T, I, 2)。
  根因: PyPTO 前端不支持 slice, 且无法把 [T, 2I] 列拼接通过 reshape 拆成 gate/up
        (列拼接 != 行拼接), 上一版所有 reshape "拆列" 逻辑非法, 且存在占位/死代码。
  修复: 放弃 slice/reshape 拆列。把 swiglu 的 gate / up 作为两个独立输入张量
        (生产挂点上由 GEMM epilogue 的两段输出直接供给, 语义等价)。
        核内变成纯 elementwise: silu(gate) * up -> +res -> *INV_SQRT2 -> cast bf16,
        仍为"单核融合 swiglu+残差+缩放+cast", 无 slice 无 reshape, 必定可编译。
        CANN 参考侧把两段拼回 [T,2I] 调 npu_swiglu, 与生产链一致。

数值语义:
  act = silu(gate) * up        (fp32 域; silu(x)=x/(1+exp(-x)), div 右为张量, 无标量除法)
  out = (act + residual) * (1/sqrt(2))   与参考链一致
  out cast 到 bf16 落盘。
"""
import math

import torch
import torch_npu
import pypto

import cap_bench_lib

T, I = 96, 2304                 # decode 满批捕获档 (32 seq x 3 tok), moe_inter=2304
INV_SQRT2 = 1.0 / math.sqrt(2.0)


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def swiglu_epilogue(gate: pypto.Tensor((T, I), pypto.DT_BF16),
                    up:   pypto.Tensor((T, I), pypto.DT_BF16),
                    res:  pypto.Tensor((T, I), pypto.DT_BF16),
                    o:    pypto.Tensor((T, I), pypto.DT_BF16)):
    # UB 预算: tile(4,1152)=4608 元素 ×4B×~6 中间 buffer ≈ 110KB < 180KB
    pypto.set_vec_tile_shapes(4, 1152)
    gf = pypto.cast(gate, pypto.DT_FP32)
    uf = pypto.cast(up, pypto.DT_FP32)
    rf = pypto.cast(res, pypto.DT_FP32)
    # silu(gate) = gate / (1 + exp(-gate)); div(tensor, tensor) 无标量除法
    e = pypto.exp(pypto.mul(gf, -1.0))        # exp(-gate); mul 标量在右
    den = pypto.add(e, 1.0)                    # add 标量在右
    silu = pypto.div(gf, den)                  # tensor/tensor
    act = pypto.mul(silu, uf)                  # swiglu
    s = pypto.mul(pypto.add(act, rf), INV_SQRT2)  # +residual, *1/sqrt2 (标量在右)
    o[:] = pypto.cast(s, pypto.DT_BF16)


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)
    # 生产布局: GEMM epilogue 分出 gate / up 两段(各 [T,I]); residual 同形
    gate = torch.randn(T, I, dtype=torch.bfloat16).npu()
    up = torch.randn(T, I, dtype=torch.bfloat16).npu()
    res = torch.randn(T, I, dtype=torch.bfloat16).npu()
    # CANN 参考用: 把两段拼回 [T,2I] (build 时算好, capture 里不重分配)
    xcat = torch.cat([gate, up], dim=-1).contiguous()
    o_pto = torch.zeros(T, I, dtype=torch.bfloat16).npu()
    o_ref = torch.zeros(T, I, dtype=torch.bfloat16).npu()

    def pto_fn():
        swiglu_epilogue(gate, up, res, o_pto)

    def cann_fn():
        # CANN 链: npu_swiglu -> +residual -> *INV_SQRT2 -> cast bf16
        act = torch_npu.npu_swiglu(xcat, dim=-1)      # [T,2I] -> [T,I]
        s = (act.float() + res.float()) * INV_SQRT2
        o_ref.copy_(s.to(torch.bfloat16))

    def check_fn():
        pto_fn()
        g, u = xcat.split(I, dim=-1)
        act = torch.nn.functional.silu(g.float()) * u.float()
        ref = ((act + res.float()) * INV_SQRT2).to(torch.bfloat16)
        torch.npu.synchronize()
        return (o_pto.float() - ref.float()).abs().max().item()

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=0.02)
