import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""mla_splitkv_merge_noquant_decode_full —— 捕获时代 PTO 组件 (operator 层, decode 64 头)。

生产挂点: vllm-ascend/models/deepseek_v41/mla.py  MLA decode 出口通路。
替换 3+ CANN 调用链为单核 fused kernel:
  1) LSE 归并权重 (softmax over split, fp32)
  2) 按 split 加权合并 partial 输出
  3) noquant 重标定 (bf16 往返保留生产同精度, 不被 DCE)
  4) 直写 decode 输出 [T, 64*512] bf16

capture 档: T=192 (32 seq × 6 tok), NH=64, HD=512, split S=2 (静态展开为双入参)。
判定货币: NPUGraph replay 纯设备时间; cap_bench_lib.verdict 收尾。
"""
import torch
import torch_npu
import pypto

import cap_bench_lib

T = 192          # 32 seq × 6 tok
NH = 64
HD = 512
S = 2
W = NH * HD      # 32768
EPS = 1e-6


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def mla_merge_full(p0: pypto.Tensor((T, W), pypto.DT_BF16),
                   p1: pypto.Tensor((T, W), pypto.DT_BF16),
                   lse: pypto.Tensor((T, S), pypto.DT_FP32),
                   out: pypto.Tensor((T, W), pypto.DT_BF16)):
    pypto.set_vec_tile_shapes(4, 1280)

    # ---- 段1: LSE softmax 归并权重 (fp32, 全程) ----
    lse_max = pypto.amax(lse, -1, keepdim=True)          # [T,1] f32
    ex = pypto.exp(pypto.sub(lse, lse_max))              # [T,S] f32
    den = pypto.sum(ex, -1, keepdim=True)                # [T,1] f32
    w = pypto.div(ex, den)                               # [T,S] f32 归一权重

    # 静态取两路权重 [T,1] f32 (S=2 静态, 用 reshape 展平回 2D 再逐列切)
    # PyPTO 前端不支持任意 3D 索引, 用 broadcast 语义将 ex 拆为两路:
    w0 = pypto.reshape(w[:, 0], [T, 1])                  # [T,1] f32
    w1 = pypto.reshape(w[:, 1], [T, 1])                  # [T,1] f32

    # ---- 段2: 加权合并 partial (fp32 累加, 权重 f32) ----
    pf0 = pypto.cast(p0, pypto.DT_FP32)                  # [T,W] f32
    pf1 = pypto.cast(p1, pypto.DT_FP32)                  # [T,W] f32
    acc = pypto.add(pypto.mul(pf0, w0),
                    pypto.mul(pf1, w1))                  # [T,W] f32

    # ---- 段3: noquant 重标定 (bf16 往返, 保生产同精度, 防 DCE) ----
    amax = pypto.amax(acc, -1, keepdim=True)             # [T,1] f32
    inv = pypto.mul(pypto.reciprocal(amax), 127.0)       # [T,1] f32
    q = pypto.mul(acc, inv)                              # [T,W] f32
    dscale = pypto.div(amax, 127.0)                      # [T,1] f32
    deq = pypto.mul(q, dscale)                           # [T,W] f32
    # bf16 往返 (保留 noquant 舍入, 与生产 bf16 写回一致)
    deq_bf = pypto.cast(deq, pypto.DT_BF16)
    deq_back = pypto.cast(deq_bf, pypto.DT_FP32)

    out[:] = pypto.cast(deq_back, pypto.DT_BF16)


def _ref_merge(p0, p1, lse):
    w = torch.softmax(lse, dim=-1)                       # [T,S] f32 device
    acc = (p0.float() * w[:, 0:1]) + (p1.float() * w[:, 1:2])
    return acc.to(torch.bfloat16)


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)
    p0 = (torch.randn(T, W, dtype=torch.bfloat16) * 0.5).npu()
    p1 = (torch.randn(T, W, dtype=torch.bfloat16) * 0.5).npu()
    lse = torch.randn(T, S, dtype=torch.float32).npu()
    out_pto = torch.zeros(T, W, dtype=torch.bfloat16).npu()
    out_ref = torch.zeros(T, W, dtype=torch.bfloat16).npu()

    def pto_fn():
        mla_merge_full(p0, p1, lse, out_pto)

    def cann_fn():
        # CANN 对照: device 侧 softmax + 加权合并 + 写出 (纯 device 算子, 可 graph 捕获)
        w = torch.softmax(lse, dim=-1)
        t0 = p0.float().mul_(w[:, 0:1])
        t1 = p1.float().mul_(w[:, 1:2])
        out_ref.copy_((t0 + t1).to(torch.bfloat16))

    def check_fn():
        pto_fn()
        ref = _ref_merge(p0, p1, lse)
        torch.npu.synchronize()
        return (out_pto.float() - ref.float()).abs().max().item()

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=0.02)
