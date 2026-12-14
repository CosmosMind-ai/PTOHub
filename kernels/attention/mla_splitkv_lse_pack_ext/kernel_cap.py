import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""mla_splitkv_lse_pack_ext —— LSE pack 后接 splitkv merge 加权求和 + 输出 cast。

挂点: vllm-ascend/models/deepseek_v41/mla.py 的 split_kv 尾段。
覆盖整链(CANN 对照 ~16-22us, ≥3 个 CANN 调用):
  1) 各 split 的 partial_lse (T, H, S) fp32 → pack 阶段: max/exp-sum 规约出每头权重
  2) splitkv_merge: 按 LSE 权重对 partial_out (T, H, S, D) 加权求和 → (T, H, D) fp32
  3) 输出 cast: fp32 → bf16 写回 attention out 缓冲

形状: T=96 (decode 捕获档), H=64 头, D=512 (head_dim), S=4 split (V4.1 splitkv 固定 4 段)。
      qk_rope64 不参与 merge 尾段。fp32 LSE/partial 输入, bf16 输出。

merge 算术: out[t,h,d] = sum_s exp(lse[t,h,s] - m) * part[t,h,s,d] / sum_s exp(lse[t,h,s] - m)
其中 m = max_s lse (数stable), 权重在 pack 段现算 (不含 H 维规约, 是 S 维规约)
"""
import torch
import torch_npu
import pypto

import cap_bench_lib

T, H, S, D = 96, 64, 4, 512
EPS = 1e-6


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def mla_splitkv_merge_pack_cast(
        lse: pypto.Tensor((T * H, S), pypto.DT_FP32),
        part: pypto.Tensor((T * H, S, D), pypto.DT_FP32),
        out: pypto.Tensor((T * H, D), pypto.DT_BF16)):
    # ---- 段 1: pack —— S 维 softmax 权重 (数stable) ----
    # m[t*h] = max_s lse[t*h, s]  (S=4 极小)
    pypto.set_vec_tile_shapes(64, S)
    m = pypto.amax(lse, -1)                                   # (T*H,) fp32

    # w[t*h, s] = exp(lse - m);  denom[t*h] = sum_s w; w /= denom
    pypto.set_vec_tile_shapes(64, S)
    m2 = pypto.reshape(m, (T * H, 1))
    w = pypto.exp(pypto.sub(lse, m2))                         # (T*H, S)
    den = pypto.sum(w, -1)                                    # (T*H,)
    den2 = pypto.reshape(den, (T * H, 1))
    wnorm = pypto.div(w, den2)                                # (T*H, S) 归一权重

    # ---- 段 2: splitkv merge —— 加权求和 D 维 ----
    # out[t*h, d] = sum_s wnorm[t*h, s] * part[t*h, s, d]
    # 广播: (T*H, S, 1) × (T*H, S, D) → (T*H, S, D) → sum_s
    pypto.set_vec_tile_shapes(16, S, 128)
    w3 = pypto.reshape(wnorm, (T * H, S, 1))
    acc = pypto.mul(part, w3)                                 # (T*H, S, D) fp32
    merged = pypto.sum(acc, 1)                                # (T*H, D) fp32

    # ---- 段 3: 输出 cast fp32 → bf16 ----
    pypto.set_vec_tile_shapes(64, 512)
    out[:] = pypto.cast(merged, pypto.DT_BF16)


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)

    lse = torch.randn(T * H, S, dtype=torch.float32).npu() * 2.0
    part = torch.randn(T * H, S, D, dtype=torch.float32).npu()
    out_pto = torch.zeros(T * H, D, dtype=torch.bfloat16).npu()
    out_ref = torch.zeros(T * H, D, dtype=torch.bfloat16).npu()

    def pto_fn():
        mla_splitkv_merge_pack_cast(lse, part, out_pto)

    def cann_fn():
        # CANN 对照: 分三段(eager 调用链), 都作用在 out_ref 上
        # 1) pack: S 维 softmax
        m = torch.amax(lse, dim=-1, keepdim=True)
        w = torch.exp(lse - m)
        w = w / torch.sum(w, dim=-1, keepdim=True)
        # 2) merge: 加权求和
        merged = torch.sum(part * w.unsqueeze(-1), dim=1)
        # 3) cast
        out_ref.copy_(merged.to(torch.bfloat16))

    def check_fn():
        pto_fn()
        # 参考用 fp64 算, 抵消 fp32 中间差异
        lse_d = lse.double()
        part_d = part.double()
        m_d = torch.amax(lse_d, dim=-1, keepdim=True)
        w_d = torch.exp(lse_d - m_d)
        w_d = w_d / torch.sum(w_d, dim=-1, keepdim=True)
        merged_d = torch.sum(part_d * w_d.unsqueeze(-1), dim=1)
        ref = merged_d.to(torch.bfloat16)
        torch.npu.synchronize()
        return (out_pto.float() - ref.float()).abs().max().item()

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=0.05)
