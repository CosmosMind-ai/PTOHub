import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""MLA splitkv merge (no-quant / pure bf16 path) —— 捕获时代候选(修复版)。

融合语义(与 CANN 链等价):
  1) partial output 拼接(逻辑 reshape 到 (T*H, S, D))
  2) LSE 合并: max -> exp(lse-max) -> sum -> 归一化权重
  3) 逆缩放 + 写回: out = sum_s w_s * o_parts[s], fp32 累加后 cast bf16

修复上一版编译失败点:
  - PTO `cast` 的 tile rank 必须与 tensor rank 一致。上一版把 4D
    `(T,H,S,D)` 直接 cast, 却给了 3 维 vec tile, expand 报
    "Tile shape size 3 is not matched the output shape size 4"。
  - 本版全部工作 tensor 统一在 3D `(T*H, S, D)` / 2D `(T*H, S)` 视图上,
    vec tile 严格 3 维, 最终输出 reshape 回 (T,H,D) 再 cast。
"""
import torch
import torch_npu
import pypto

import cap_bench_lib

# ---- 形状 (decode capture 档) ----
T = 192          # 32 seq × 6 tok 满批
H = 64           # attention heads
D = 512          # v head dim
S = 8            # splitkv partitions
N = T * H        # 归约行数


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def mla_splitkv_merge_noquant(
        o_parts: pypto.Tensor((T, H, S, D), pypto.DT_BF16),
        lse: pypto.Tensor((T, H, S), pypto.DT_FP32),
        out: pypto.Tensor((T, H, D), pypto.DT_BF16)):
    # ---------- 1) LSE 合并, 在 2D (N, S) 上做 ----------
    pypto.set_vec_tile_shapes(8, S)
    lse2 = pypto.reshape(lse, (N, S))            # (N, S)
    m = pypto.amax(lse2, -1)                     # (N,)
    m_b = pypto.reshape(m, (N, 1))
    e = pypto.exp(pypto.sub(lse2, m_b))          # (N, S)
    ssum = pypto.sum(e, -1)                      # (N,)
    ssum_b = pypto.reshape(ssum, (N, 1))
    w = pypto.div(e, ssum_b)                     # (N, S) 归一化权重

    # ---------- 2) 逆缩放 + 沿 split 求和, 3D (N, S, D) ----------
    # 2*8*512=8K 元素 * 4B * 3buf ≈ 96KB, 安全
    pypto.set_vec_tile_shapes(2, S, D)
    parts3 = pypto.reshape(o_parts, (N, S, D))   # 3D 视图
    w3 = pypto.reshape(w, (N, S, 1))             # 3D 广播权重
    parts_f = pypto.cast(parts3, pypto.DT_FP32)  # (N,S,D) fp32 (rank3 tile ok)
    weighted = pypto.mul(parts_f, w3)            # (N,S,D)
    merged = pypto.sum(weighted, 1)              # (N,D) fp32

    # ---------- 3) 写回: reshape 到 (T,H,D) 再 cast bf16 ----------
    merged3 = pypto.reshape(merged, (T, H, D))   # 3D, rank 对齐输出
    out[:] = pypto.cast(merged3, pypto.DT_BF16)


def _ref_merge(o_parts, lse):
    p = o_parts.float()                        # (T,H,S,D)
    l = lse.float()                            # (T,H,S)
    m = l.amax(dim=-1, keepdim=True)
    e = (l - m).exp()
    s = e.sum(dim=-1, keepdim=True)
    w = (e / s).unsqueeze(-1)                  # (T,H,S,1)
    out = (p * w).sum(dim=2)                   # (T,H,D)
    return out.bfloat16()


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)
    o_parts = (torch.randn(T, H, S, D, dtype=torch.bfloat16) * 0.5).npu()
    lse = (torch.randn(T, H, S, dtype=torch.float32) * 2.0 + 5.0).npu()
    o_pto = torch.zeros(T, H, D, dtype=torch.bfloat16).npu()
    o_ref = torch.zeros(T, H, D, dtype=torch.bfloat16).npu()

    def pto_fn():
        mla_splitkv_merge_noquant(o_parts, lse, o_pto)

    def cann_fn():
        # CANN 对照: 生产 splitkv merge 收尾的等价调用链
        p = o_parts
        l = lse
        m = torch.max(l, dim=-1, keepdim=True)[0]
        e = torch.exp(l - m)
        s = torch.sum(e, dim=-1, keepdim=True)
        w = (e / s).unsqueeze(-1)
        r = (p.float() * w).sum(dim=2)
        o_ref.copy_(r.bfloat16())

    def check_fn():
        pto_fn()
        ref = _ref_merge(o_parts, lse)
        torch.npu.synchronize()
        return (o_pto.float() - ref.float()).abs().max().item()

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=0.05)
