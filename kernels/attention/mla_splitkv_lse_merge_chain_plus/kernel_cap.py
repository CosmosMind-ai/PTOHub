import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""kernel_cap.py —— mla_splitkv_lse_merge_chain_plus (修复版) @ FULL_DECODE_ONLY。

链路语义(单 kernel 接管, 保 3 段融合):
  1) 分片 rescale:   o_i * exp(lse_i - lse_max)
  2) 分片 accumulate -> acc
  3) LSE 重归一化:   acc / sum(exp(lse_i - lse_max))
  4) 输出 RMSNorm:   rms_norm(bf16(normed), w)

修复要点:
  - vec tile 由 (64,512) 收窄到 (1,512), 单 tile 元素数 512, 3 buffer 约 6KB,
    彻底避开 UB 196608B 上限 (上一版 (64,512)×3 = 384KB 直接 OoO)。
  - 行广播 (M,512) × (M,1) 通过 trailing-dim=1 tile 广播完成;
    set_vec_tile_shapes(1,512) 保证 M 维切为 1 行, lse tile 为 (1,1),
    与 o 的 (1,512) 行广播是 PyPTO 支持的标准模式。
  - rms_norm 沿用模板已真机验证的内置算子表示, 输入为 bf16 cast 后的 normed。
  - 静态形状, 无 sync/.item()/D2H/print, build() 三闭包契约。
"""
import torch
import torch_npu
import pypto

import cap_bench_lib

SEQ, HEAD, HD = 32, 64, 512
M = SEQ * HEAD                 # 2048
S = 6                          # splitkv 分片数
EPS = 1e-6


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def merge_p(o0: pypto.Tensor((M, HD), pypto.DT_FP32),
            o1: pypto.Tensor((M, HD), pypto.DT_FP32),
            o2: pypto.Tensor((M, HD), pypto.DT_FP32),
            o3: pypto.Tensor((M, HD), pypto.DT_FP32),
            o4: pypto.Tensor((M, HD), pypto.DT_FP32),
            o5: pypto.Tensor((M, HD), pypto.DT_FP32),
            l0: pypto.Tensor((M, 1), pypto.DT_FP32),
            l1: pypto.Tensor((M, 1), pypto.DT_FP32),
            l2: pypto.Tensor((M, 1), pypto.DT_FP32),
            l3: pypto.Tensor((M, 1), pypto.DT_FP32),
            l4: pypto.Tensor((M, 1), pypto.DT_FP32),
            l5: pypto.Tensor((M, 1), pypto.DT_FP32),
            w: pypto.Tensor((HD,), pypto.DT_BF16),
            out: pypto.Tensor((M, HD), pypto.DT_BF16)):
    # 单行 tile: UB 侧 o/acc 各 512×4B=2KB, lse 4B, 中间量极小, 富余大
    pypto.set_vec_tile_shapes(1, 512)

    # 1) lse_max = max(l0..l5)  ([M,1])
    lmax = pypto.maximum(l0, l1)
    lmax = pypto.maximum(lmax, l2)
    lmax = pypto.maximum(lmax, l3)
    lmax = pypto.maximum(lmax, l4)
    lmax = pypto.maximum(lmax, l5)

    # 2) 分片权重 w_i = exp(lse_i - lmax)  ([M,1])
    w0 = pypto.exp(pypto.sub(l0, lmax))
    w1 = pypto.exp(pypto.sub(l1, lmax))
    w2 = pypto.exp(pypto.sub(l2, lmax))
    w3 = pypto.exp(pypto.sub(l3, lmax))
    w4 = pypto.exp(pypto.sub(l4, lmax))
    w5 = pypto.exp(pypto.sub(l5, lmax))

    # 3) 行广播加权 + accumulate:  acc = Σ o_i * w_i
    acc = pypto.mul(o0, w0)
    acc = pypto.add(acc, pypto.mul(o1, w1))
    acc = pypto.add(acc, pypto.mul(o2, w2))
    acc = pypto.add(acc, pypto.mul(o3, w3))
    acc = pypto.add(acc, pypto.mul(o4, w4))
    acc = pypto.add(acc, pypto.mul(o5, w5))

    # 4) LSE 重归一化:  denom = Σ w_i,  normed = acc * (1/denom)
    denom = pypto.add(w0, w1)
    denom = pypto.add(denom, w2)
    denom = pypto.add(denom, w3)
    denom = pypto.add(denom, w4)
    denom = pypto.add(denom, w5)
    inv = pypto.reciprocal(denom)
    normed = pypto.mul(acc, inv)

    # 5) 输出 RMSNorm 段:  bf16(normed) 走内置 rms_norm
    nrm = pypto.rms_norm(pypto.cast(normed, pypto.DT_BF16), w, epsilon=EPS)

    out[:] = nrm


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)

    os_ = [torch.randn(M, HD, dtype=torch.float32).npu() for _ in range(S)]
    lses = [torch.randn(M, 1, dtype=torch.float32).npu() for _ in range(S)]
    w = torch.randn(HD, dtype=torch.bfloat16).npu()

    o_pto = torch.zeros(M, HD, dtype=torch.bfloat16).npu()
    o_ref = torch.zeros(M, HD, dtype=torch.bfloat16).npu()

    def pto_fn():
        merge_p(*os_, *lses, w, o_pto)

    # ---- CANN 参考链: rescale + accumulate + lse 重归一 + rms_norm ----
    def cann_fn():
        lmax = lses[0]
        for i in range(1, S):
            lmax = torch.maximum(lmax, lses[i])
        ws = [torch.exp(lses[i] - lmax) for i in range(S)]
        acc = os_[0] * ws[0]
        denom = ws[0]
        for i in range(1, S):
            acc = acc + os_[i] * ws[i]
            denom = denom + ws[i]
        normed = acc / denom
        nb = normed.to(torch.bfloat16)
        rms = torch_npu.npu_rms_norm(nb, w, epsilon=EPS)[0]
        o_ref.copy_(rms)

    def check_fn():
        pto_fn()
        cann_fn()
        torch.npu.synchronize()
        return (o_pto.float() - o_ref.float()).abs().max().item()

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    # bf16 输出 + lse/exp 链多次 fp32→bf16 收紧, tol 取 0.05
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=0.05)
