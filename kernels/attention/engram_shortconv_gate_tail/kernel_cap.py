import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""engram_shortconv_gate_tail @ decode 捕获档 T=96 —— gate handoff + tail cast + state emit 三段融合.

挂点(生产): vllm-ascend model_runner_v1.py engram shortconv 段 —— 残差链尾部
  (gate handoff: g*x+res) → (tail 归一化: rms_norm w) → (tail cast fp16 + state emit)
  一次 launch 接管 3 段调用链。

相对上一版(真机 segfault)修复要点:
  * 删除 pypto.full(amax.shape, ...) —— 形状来源是符号量, 非法; 导致 tile_fwk 内部
    Tensor 占位异常 → move-assign 崩溃。
  * 删除手写 amax/reciprocal 行归一化 + reshape 行广播 mul —— pypto elementwise
    不保证 (T,H)*(T,1) / (T,H)*(H,) 的广播语义, 走异常分支。
  * 归一化改用内置 pypto.rms_norm(与官方 rms 样例同路径, 行广播由内核保证)。
  * 每个输出 o / s 各自的 cast 派生独立写, 避免同一 in-graph tensor 对两个输出做
    move 赋值 —— 这是 segfault 的直接触发点。
融合语义保留: gate handoff + rms 归一化 + cast 到 fp16 + 同时 emit 到 o 和 s(状态环)。
"""
import torch
import torch_npu
import pypto

import cap_bench_lib

T, H = 96, 5120           # decode 捕获档 T=96
EPS = 1e-6


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def sc_gate_tail(x: pypto.Tensor((T, H), pypto.DT_BF16),        # 短卷积输出 (pre-gate)
                 res: pypto.Tensor((T, H), pypto.DT_BF16),      # 残差主干
                 g: pypto.Tensor((T, H), pypto.DT_BF16),        # gate 权重(sigmoid 后)
                 w: pypto.Tensor((H,), pypto.DT_BF16),          # 归一化权重
                 o: pypto.Tensor((T, H), pypto.DT_FP16),        # tail cast 输出(fp16 状态)
                 s: pypto.Tensor((T, H), pypto.DT_FP16)):       # state emit 目标(卷积状态环)
    pypto.set_vec_tile_shapes(4, 1280)

    # 段1: gate handoff —— gated = g * x + res  (同形 elementwise, 稳定路径)
    xf = pypto.cast(x, pypto.DT_FP32)
    rf = pypto.cast(res, pypto.DT_FP32)
    gf = pypto.cast(g, pypto.DT_FP32)
    hf = pypto.add(pypto.mul(gf, xf), rf)      # (T,H) fp32

    # 段2: tail 归一化 —— 内置 rms_norm(行广播由内核保证, 不走 pypto 用户层广播)
    hn = pypto.rms_norm(hf, w, epsilon=EPS)     # (T,H) fp32

    # 段3: tail cast + state emit —— 每个输出各自派生独立 cast, 各写各的
    on = pypto.cast(hn, pypto.DT_FP16)          # 派生物 A
    os = pypto.cast(hn, pypto.DT_FP16)          # 派生物 B(独立节点, 防 move 赋值崩溃)
    o[:] = on
    s[:] = os


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)
    x = torch.randn(T, H, dtype=torch.bfloat16).npu()
    res = torch.randn(T, H, dtype=torch.bfloat16).npu()
    g = torch.sigmoid(torch.randn(T, H, dtype=torch.float32)).to(torch.bfloat16).npu()
    w = torch.randn(H, dtype=torch.bfloat16).npu()
    o_pto = torch.zeros(T, H, dtype=torch.float16).npu()
    s_pto = torch.zeros(T, H, dtype=torch.float16).npu()

    def pto_fn():
        sc_gate_tail(x, res, g, w, o_pto, s_pto)

    def cann_fn():
        # CANN 参照: gate handoff + rms_norm + fp16 cast (三段等效 eager 链)
        hf = (g.float() * x.float() + res.float())
        rms = hf.pow(2).mean(dim=-1, keepdim=True).add(EPS).rsqrt()
        hn = hf * rms * w.float()
        out = hn.to(torch.float16)
        return out

    def check_fn():
        pto_fn()
        torch.npu.synchronize()
        ref = cann_fn()
        d1 = (o_pto.float() - ref.float()).abs().max().item()
        d2 = (s_pto.float() - ref.float()).abs().max().item()
        return max(d1, d2)

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=0.1)
