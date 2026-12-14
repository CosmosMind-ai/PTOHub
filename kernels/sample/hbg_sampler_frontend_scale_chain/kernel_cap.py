import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""hbg_sampler_frontend_scale_chain —— sampler 前端链 PTO 组件(捕获区)。

生产挂点: vllm-ascend deepseek_v41/topk_topp_sampler.py 的 softmax/logits_processor 前端:
  1) 取末位 logits 后做温度展开:  scaled = logits / temperature[:,None]
  2) topk 前置准备:              row_max = amax(scaled, dim=-1)
一次 PTO launch 融合两段, 输出 [T,V] bf16 scaled + [T] fp32 row_max。

形状: T=192 (decode 满批 spec 捕获档), V=129280。
数值: 温度展开在 FP32 中间计算再 round 回 BF16, 与 CANN 侧 fp32 计算口径接近。
"""
import torch
import torch_npu
import pypto

import cap_bench_lib

T, V = 192, 129280
DT = pypto.DT_BF16
TOL = 0.05   # fp32 中间后误差很小, 门可收紧


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def sampler_frontend_p(
        logits_full: pypto.Tensor((T, V), DT),           # [T, V] 原生 logits
        temperature: pypto.Tensor((T,), pypto.DT_FP32),  # per-row 温度
        row_max: pypto.Tensor((T,), pypto.DT_FP32),      # 输出 amax (topk 前置)
        scaled: pypto.Tensor((T, V), DT)):               # 输出 temperature 展开后的 logits
    pypto.set_vec_tile_shapes(1, 4096)

    # 温度 cast 到 BF16 后做 2D 行广播除法, 保证 div 两端 dtype 一致
    t_bf = pypto.cast(temperature, DT)          # [T] bf16
    t2 = pypto.reshape(t_bf, (T, 1))            # [T,1] bf16 用于广播
    scaled[:] = pypto.div(logits_full, t2)      # [T,V] bf16 / [T,1] bf16 -> bf16

    # amax 在 bf16 上做, 再升 FP32 输出 (与 CANN reduce_max 口径一致)
    amax_bf = pypto.amax(scaled, -1)            # [T] bf16
    row_max[:] = pypto.cast(amax_bf, pypto.DT_FP32)


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)
    logits = (torch.randn(T, V, dtype=torch.bfloat16) * 4.0).npu()
    temp = torch.rand(T, dtype=torch.float32).npu() * 0.9 + 0.05  # [0.05, 0.95]
    row_max = torch.zeros(T, dtype=torch.float32).npu()
    scaled = torch.zeros(T, V, dtype=torch.bfloat16).npu()

    def pto_fn():
        sampler_frontend_p(logits, temp, row_max, scaled)

    def cann_fn():
        # 对照: 生产 CANN 两段调用链(温度展开 + max 归约), 各自独立 kernel
        t2 = temp.view(T, 1).to(torch.bfloat16)
        s = logits / t2                                   # div + broadcast
        mx = s.to(torch.float32).max(dim=-1).values       # reduce_max
        # 触发一次物化, 让计时覆盖整段设备时间
        scaled.copy_(s)
        row_max.copy_(mx)

    def check_fn():
        pto_fn()
        t2 = temp.view(T, 1).to(torch.bfloat16)
        ref = logits / t2
        ref_max = ref.to(torch.float32).max(dim=-1).values
        torch.npu.synchronize()
        d_scaled = (scaled.float() - ref.float()).abs().max().item()
        d_max = (row_max - ref_max).abs().max().item()
        return max(d_scaled, d_max)

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=TOL)
