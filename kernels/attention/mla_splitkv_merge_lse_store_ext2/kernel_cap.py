import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""MLA split-KV merge: LSE fold + direct store, split_kv=4 中批 (decode 捕获档)。

修复点(vs 上一版):
  - 删除残留的 `s0 = pypto.mul(o0, w0)` 调试行 —— 该行 bf16×fp32 触发
    ERR_PARAM_DTYPE_UNSUPPORTED。pypto 的逐元素 op 要求两侧 dtype 一致。
  - 段3 全部走 fp32: cast(o_i, FP32) * w_i(fp32) -> fp32 累加 -> 最后单个 cast 到 bf16。
  - 段1 amax / 段2 exp / 归一 均在 fp32 [M,1], 不与 bf16 混算。
  - vec_tile 收窄到 (4, 512): UB ~88KB (4*512*4B * ~11 张量), 稳过 180KB 预算。

形状: split_kv=4, 每 split [B*Hq=1024, D=512] bf16 partial_out
      + 每 split [1024, 1] fp32 lse。合并输出 [1024, 512] bf16。
摊平成 2D [M, D] 处理, 规避 3D 广播限制。
"""
import torch
import torch_npu
import pypto

import cap_bench_lib

B, HQ, D = 16, 64, 512
SPLIT = 4
M = B * HQ                       # 1024 行
EPS_F = 1e-6


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def mla_splitkv_merge_lse_p(
        o0: pypto.Tensor((M, D), pypto.DT_BF16),
        o1: pypto.Tensor((M, D), pypto.DT_BF16),
        o2: pypto.Tensor((M, D), pypto.DT_BF16),
        o3: pypto.Tensor((M, D), pypto.DT_BF16),
        l0: pypto.Tensor((M, 1), pypto.DT_FP32),
        l1: pypto.Tensor((M, 1), pypto.DT_FP32),
        l2: pypto.Tensor((M, 1), pypto.DT_FP32),
        l3: pypto.Tensor((M, 1), pypto.DT_FP32),
        out: pypto.Tensor((M, D), pypto.DT_BF16)):
    # (4, 512) fp32 tile = 8KB; ~11 张量 += 88KB, 远低于 ~180KB UB 预算
    pypto.set_vec_tile_shapes(4, 512)

    # --- 段1: LSE 4 路 amax fold, 全 fp32, 形状 [M,1] ---
    m01 = pypto.maximum(l0, l1)
    m23 = pypto.maximum(l2, l3)
    mmax = pypto.maximum(m01, m23)

    # --- 段2: exp(lse_i - mmax) 权重 + 行和归一, fp32 ---
    w0 = pypto.exp(pypto.sub(l0, mmax))
    w1 = pypto.exp(pypto.sub(l1, mmax))
    w2 = pypto.exp(pypto.sub(l2, mmax))
    w3 = pypto.exp(pypto.sub(l3, mmax))
    wsum = pypto.add(pypto.add(w0, w1), pypto.add(w2, w3))
    rden = pypto.reciprocal(pypto.add(wsum, EPS_F))
    w0 = pypto.mul(w0, rden)
    w1 = pypto.mul(w1, rden)
    w2 = pypto.mul(w2, rden)
    w3 = pypto.mul(w3, rden)

    # --- 段3: 显式 fp32 cast, 同 dtype 广播乘 + 4 路归约 ---
    f0 = pypto.cast(o0, pypto.DT_FP32)
    f1 = pypto.cast(o1, pypto.DT_FP32)
    f2 = pypto.cast(o2, pypto.DT_FP32)
    f3 = pypto.cast(o3, pypto.DT_FP32)
    acc = pypto.add(
        pypto.add(pypto.mul(f0, w0), pypto.mul(f1, w1)),
        pypto.add(pypto.mul(f2, w2), pypto.mul(f3, w3)),
    )

    # --- 段4: 单次 cast 落 bf16 + 直接 store 到持久 out ---
    out[:] = pypto.cast(acc, pypto.DT_BF16)


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)

    p_out = [torch.randn(M, D, dtype=torch.bfloat16).npu() for _ in range(SPLIT)]
    p_lse = [torch.randn(M, 1, dtype=torch.float32).npu() for _ in range(SPLIT)]
    out_pto = torch.zeros(M, D, dtype=torch.bfloat16).npu()
    out_ref = torch.zeros(M, D, dtype=torch.bfloat16).npu()

    # cann 参照侧用独立输入, 避免任何 in-place 副作用串扰计时
    c_out = [x.clone() for x in p_out]
    c_lse = [x.clone() for x in p_lse]

    def pto_fn():
        mla_splitkv_merge_lse_p(
            p_out[0], p_out[1], p_out[2], p_out[3],
            p_lse[0], p_lse[1], p_lse[2], p_lse[3],
            out_pto,
        )

    def cann_fn():
        # CANN 三段相加口径: amax -> softmax 权重 -> 加权求和 -> bf16
        ls = torch.cat(c_lse, dim=-1)              # [M,4] fp32
        lmax = ls.max(dim=-1, keepdim=True).values
        w = (ls - lmax).exp()
        w = w / w.sum(dim=-1, keepdim=True)
        acc = c_out[0].float() * w[:, 0:1]
        for i in range(1, SPLIT):
            acc = acc + c_out[i].float() * w[:, i:i + 1]
        out_ref.copy_(acc.to(torch.bfloat16))

    def check_fn():
        pto_fn()
        cann_fn()
        torch.npu.synchronize()
        return (out_pto.float() - out_ref.float()).abs().max().item()

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=0.05)
