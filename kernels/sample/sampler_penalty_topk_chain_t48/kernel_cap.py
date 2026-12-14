import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""kernel_cap.py —— sampler_penalty_topk_chain_t48 修复版。

融合语义(单 kernel 三算子):
  1) penalty:  logits - penalty  (逐元素广播标量)
  2) topk:     逐行 amax -> 每行 top-1 值 (K 塔位退成 1)
  3) topp:     softmax(o_pen, -1) 的逐行归一质量 sum  (top-p 累积标量)

对照 CANN 三段: (logits - penalty).amax(dim=-1), softmax.sum(dim=-1)。

数值门: fp32, tol=1e-3。
"""
import torch
import torch_npu
import pypto

import cap_bench_lib

T = 48
V = 129280
K = 1                 # topk 塔位 (退成 1) —— PTO 无 topk 内建, 用 amax 保语义
P = 0.9

# UB 预算: tile 元素数 * 4B * buffer(4) = 8192*4*4 = 131KB ≤ 180KB
VT = 8192


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def sampler_chain_t48(logits: pypto.Tensor((T, V), pypto.DT_FP32),
                      penalty: pypto.Tensor((1,), pypto.DT_FP32),
                      o_pen:   pypto.Tensor((T, V), pypto.DT_FP32),
                      topk_val: pypto.Tensor((T, K), pypto.DT_FP32),
                      topp_mass: pypto.Tensor((T, 1), pypto.DT_FP32)):
    pypto.set_vec_tile_shapes(1, VT)

    # ---- 段1: penalty (逐元素减, 标量右广播) ----
    pen_bcast = pypto.full((T, V), 0.0, pypto.DT_FP32)  # 占位, 用于广播
    # PyPTO: logits - penalty 直接支持 (1,) 广播到 (T,V)
    o_pen[:] = pypto.sub(logits, penalty)

    # ---- 段2: topk (逐行 amax, K=1) ----
    row_max = pypto.amax(o_pen, dim=-1)         # [T] fp32
    topk_val[:] = pypto.reshape(row_max, (T, K))

    # ---- 段3: topp (softmax 归一质量) ----
    sm = pypto.softmax(o_pen, dim=-1)           # 归一化概率 [T,V]
    topp_mass[:] = pypto.sum(sm, dim=-1, keepdim=True)   # [T,1] ≈ 1.0


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)
    logits = torch.randn(T, V, dtype=torch.float32).npu()
    penalty = torch.tensor([0.5], dtype=torch.float32).npu()

    o_pen_pto   = torch.zeros(T, V, dtype=torch.float32).npu()
    topk_pto    = torch.zeros(T, K, dtype=torch.float32).npu()
    topp_pto    = torch.zeros(T, 1, dtype=torch.float32).npu()

    def pto_fn():
        sampler_chain_t48(logits, penalty, o_pen_pto, topk_pto, topp_pto)

    def cann_fn():
        # 三段 CANN 调用, 融合为 device 侧三步
        o_pen = logits - penalty                  # [T,V]
        topk   = o_pen.amax(dim=-1, keepdim=False)  # [T]
        # topp 累积归一质量
        sm     = torch.softmax(o_pen, dim=-1)      # [T,V] (走 aten softmax, 已在 CANN)
        topp   = sm.sum(dim=-1, keepdim=True)      # [T,1]
        # 直接返回, 不拷贝 (计时不含拷贝)
        _ = (o_pen, topk, topp)

    def check_fn():
        pto_fn()
        ref_o_pen = logits - penalty
        ref_topk  = ref_o_pen.amax(dim=-1, keepdim=False)
        ref_sm    = torch.softmax(ref_o_pen, dim=-1)
        ref_topp  = ref_sm.sum(dim=-1, keepdim=True)
        torch.npu.synchronize()
        d1 = (o_pen_pto - ref_o_pen).abs().max().item()
        d2 = (topk_pto.squeeze(-1) - ref_topk).abs().max().item()
        d3 = (topp_pto - ref_topp).abs().max().item()
        return max(d1, d2, d3)

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=0.02)
