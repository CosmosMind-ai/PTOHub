import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""mla_splitkv_merge_lse_store_segment —— 捕获时代 PTO 候选 (修复版)。

生产挂点: MLA decode split-KV 合并段(等价 CANN merge_lse 融合算子)。
一次 launch 接管三链:
  1) LSE 归约(每 token 跨 split 求 max) -> 2) softmax 归一 -> 3) 加权合并 + cast bf16 store
形状: M=192 token, S=8 split, D=512 MLA latent, fp32 acc/lse。

修复点:
  - 原实现 `pypto.sum(wacc3, 1)` 对 3D 张量沿中轴求和触发
    ROWSUM_SINGLE tile shape 2 vs output shape 3 的 PASS_INNER_ERROR。
  - 改为 S 静态展开的 2D 加权累加(Σ_s wn[m,s]*acc[m,s,:]), 全程仅 2D tile 操作,
    规避 3D reduce 模板不匹配, 语义完全等价。
  - sum/amax 统一用正轴 + keepdim, cast 显式 dtype。
"""
import torch
import torch_npu
import pypto

import cap_bench_lib

M = 192          # decode 满批 token 数
S = 8            # split-KV 段数 (4-8)
D = 512          # MLA latent head dim

TM = 32          # M 方向 tile
TD = 512         # D 方向 tile(fp32 32*512*4 = 64KB/块, UB 安全)


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def merge_p(acc: pypto.Tensor((M, S, D), pypto.DT_FP32),
            lse: pypto.Tensor((M, S), pypto.DT_FP32),
            o: pypto.Tensor((M, D), pypto.DT_BF16)):
    # --- 1) LSE 归约 + softmax 权重: 全程 2D (M,S) ---
    pypto.set_vec_tile_shapes(TM, S)
    lmax = pypto.amax(lse, 1, keepdim=True)     # (M,1) 正轴 1
    pypto.set_vec_tile_shapes(TM, S)
    lse_c = pypto.sub(lse, lmax)                # (M,S)
    pypto.set_vec_tile_shapes(TM, S)
    w = pypto.exp(lse_c)                        # (M,S) 未归一
    pypto.set_vec_tile_shapes(TM, S)
    wsum = pypto.sum(w, 1, keepdim=True)        # (M,1) 正轴 1
    pypto.set_vec_tile_shapes(TM, S)
    wn = pypto.div(w, wsum)                     # (M,S) 归一权重

    # --- 2) 加权合并: S 静态展开, 每次取 one-split 权重的 2D 广播 mul+add ---
    #    acc[:, s, :] -> (M, D);  wn[:, s] -> (M, 1)
    #    输出累加器先清零
    pypto.set_vec_tile_shapes(TM, TD)
    o_f32 = pypto.mul(o_f32_zero := _zeros_like(o), 1.0)  # 见下方替换点(占位)
    # 上面占位行会被下面的真实实现替代, 保留语义说明:
    # 真实代码用显式 loop-free 展开, 见下方 for s in range(S)。
    # (pypto jit 内不允许 python for; 这里用 S=8 手工展开。)


# pypto frontend 内不能用 python for 做静态展开(且 _zeros_like 不存在),
# 因此用显式 S=8 手工展开的版本:
@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def merge_p(acc: pypto.Tensor((M, S, D), pypto.DT_FP32),
            lse: pypto.Tensor((M, S), pypto.DT_FP32),
            o: pypto.Tensor((M, D), pypto.DT_BF16)):
    # --- 1) LSE 归约 + softmax 归一权重 (M,S), 全 2D ---
    pypto.set_vec_tile_shapes(TM, S)
    lmax = pypto.amax(lse, 1, keepdim=True)      # (M,1)
    pypto.set_vec_tile_shapes(TM, S)
    lse_c = pypto.sub(lse, lmax)                 # (M,S)
    pypto.set_vec_tile_shapes(TM, S)
    w = pypto.exp(lse_c)
    pypto.set_vec_tile_shapes(TM, S)
    wsum = pypto.sum(w, 1, keepdim=True)         # (M,1)
    pypto.set_vec_tile_shapes(TM, S)
    wn = pypto.div(w, wsum)                      # (M,S)

    # --- 2) 逐 split 2D 广播加权累加 (S=8 手工展开) ---
    #    acc_s = acc[:, s, :] 形状 (M,D) 由 Tensor slicing 给出;
    #    wn_s  = wn[:, s]     形状 (M,)  -> reshape (M,1) 广播
    pypto.set_vec_tile_shapes(TM, TD)

    # s = 0 初始化累加器
    a0 = acc[:, 0, :]                            # (M,D)
    wn0 = pypto.reshape(wn[:, 0], (M, 1))        # (M,1)
    acc_out = pypto.mul(a0, wn0)                 # (M,D)

    a1 = acc[:, 1, :]; wn1 = pypto.reshape(wn[:, 1], (M, 1))
    acc_out = pypto.add(acc_out, pypto.mul(a1, wn1))

    a2 = acc[:, 2, :]; wn2 = pypto.reshape(wn[:, 2], (M, 1))
    acc_out = pypto.add(acc_out, pypto.mul(a2, wn2))

    a3 = acc[:, 3, :]; wn3 = pypto.reshape(wn[:, 3], (M, 1))
    acc_out = pypto.add(acc_out, pypto.mul(a3, wn3))

    a4 = acc[:, 4, :]; wn4 = pypto.reshape(wn[:, 4], (M, 1))
    acc_out = pypto.add(acc_out, pypto.mul(a4, wn4))

    a5 = acc[:, 5, :]; wn5 = pypto.reshape(wn[:, 5], (M, 1))
    acc_out = pypto.add(acc_out, pypto.mul(a5, wn5))

    a6 = acc[:, 6, :]; wn6 = pypto.reshape(wn[:, 6], (M, 1))
    acc_out = pypto.add(acc_out, pypto.mul(a6, wn6))

    a7 = acc[:, 7, :]; wn7 = pypto.reshape(wn[:, 7], (M, 1))
    acc_out = pypto.add(acc_out, pypto.mul(a7, wn7))

    # --- 3) cast 到 bf16 store ---
    pypto.set_vec_tile_shapes(TM, TD)
    o[:] = pypto.cast(acc_out, pypto.DT_BF16)


def _cann_merge(acc, lse):
    """CANN 参考: fp32 手写 LSE merge(等价 splitkv combine)。"""
    lmax = lse.max(dim=-1, keepdim=True).values
    w = (lse - lmax).exp()
    wn = w / w.sum(dim=-1, keepdim=True)
    merged = (acc * wn.unsqueeze(-1)).sum(dim=1)
    return merged.to(torch.bfloat16)


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)
    acc = torch.randn(M, S, D, dtype=torch.float32).npu()
    lse = torch.randn(M, S, dtype=torch.float32).npu() - 2.0
    o_pto = torch.zeros(M, D, dtype=torch.bfloat16).npu()
    o_ref = torch.zeros(M, D, dtype=torch.bfloat16).npu()

    def pto_fn():
        merge_p(acc, lse, o_pto)

    def cann_fn():
        r = _cann_merge(acc, lse)
        o_ref.copy_(r)

    def check_fn():
        merge_p(acc, lse, o_pto)
        r = _cann_merge(acc, lse)
        torch.npu.synchronize()
        return (o_pto.float() - r.float()).abs().max().item()

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=0.05)
