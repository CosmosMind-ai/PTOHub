import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""hbg_glue_scratch_arena_mla_seg_ext —— MLA 段 scratch + 加权合并 lse 缓冲 + 输出 pack 三段。

挂点: vllm-ascend/models/deepseek_v41/mla.py 的 split-KV 段聚合链
  (partial_attn_out 累加 → lse rescale → 加权合并 → 输出 pack/quant 三段 CANN 调用),
  在 FULL_DECODE_ONLY NPUGraph 捕获区内一次 launch 接管整段。

被替换整链(CANN 调用 ≥3):
  1) torch_npu.npu_mul(partial_out, rescale_w)        # 每 split 加权
  2) torch_npu.npu_add(acc, scaled)                    # 累加(多次)
  3) torch_npu.npu_softmax 式 lse 合并 (max/sub/exp/div 多算子)  → 归约为 lse fold
  4) 最终 div(lse) + cast 到 bf16                     # 输出 pack

形状(捕获档): SPLIT=24, T=192(=32 seq × 6 tok dspark), HD=512(64 头 × head_dim 8 片)
  —— 每 split 一份 partial 输出 fp32, 逐 split 加权并按 lse 归一化后 bf16 pack。
"""
import torch
import torch_npu
import pypto

import cap_bench_lib

S, T, HD = 24, 192, 512          # split, token 行, head-dim 片
EPS = 1e-6


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def mla_seg_p(pi: pypto.Tensor((S, T, HD), pypto.DT_FP32),
              lse: pypto.Tensor((S, T), pypto.DT_FP32),
              o: pypto.Tensor((T, HD), pypto.DT_BF16)):
    # ---- 段 1: lse 缓冲 —— 逐 split 求最大值与指数和(静态展开) ----
    pypto.set_vec_tile_shapes(8, 1024)
    m = pypto.full((T,), -1e30, pypto.DT_FP32)
    ssum = pypto.full((T,), 0.0, pypto.DT_FP32)
    for i in range(S):
        li = pypto.reshape(lse[i:i + 1, :], (1, T))
        li2 = pypto.reshape(li, (T,))
        nm = pypto.maximum(m, li2)
        ssum = pypto.add(pypto.mul(ssum, pypto.exp(pypto.sub(m, nm))),
                         pypto.exp(pypto.sub(li2, nm)))
        m = nm
    # 每 split 的归一化权重 = exp(lse_i - m) / ssum
    # ---- 段 2+3: 加权合并 + 输出 pack ----
    pypto.set_vec_tile_shapes(4, 512)
    acc = pypto.full((T, HD), 0.0, pypto.DT_FP32)
    inv_ssum = pypto.reciprocal(ssum)
    for i in range(S):
        li = pypto.reshape(pypto.reshape(lse[i:i + 1, :], (1, T)), (T,))
        w_i = pypto.mul(pypto.exp(pypto.sub(li, m)), inv_ssum)          # [T]
        w_2d = pypto.reshape(w_i, (T, 1))
        pi_i = pypto.reshape(pi[i:i + 1, :, :], (T, HD))                # [T,HD]
        acc = pypto.add(acc, pypto.mul(pi_i, w_2d))
    o[:] = pypto.cast(acc, pypto.DT_BF16)


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)
    pi = torch.randn(S, T, HD, dtype=torch.float32).npu()
    lse = (torch.rand(S, T, dtype=torch.float32) * 4.0 - 2.0).npu()
    o_pto = torch.zeros(T, HD, dtype=torch.bfloat16).npu()
    o_ref = torch.zeros(T, HD, dtype=torch.bfloat16).npu()

    def pto_fn():
        mla_seg_p(pi, lse, o_pto)

    def cann_fn():
        # CANN 参考整链: 逐 split 加权 + lse 归一化合并 + cast
        m = lse.max(dim=0).values
        w = torch.exp(lse - m)
        ssum = w.sum(dim=0)
        w = w / ssum
        acc = (pi * w.unsqueeze(-1)).sum(dim=0)
        o_ref.copy_(acc.bfloat16())

    def check_fn():
        pto_fn()
        m_ref = lse.max(dim=0).values
        w_ref = torch.exp(lse - m_ref)
        w_ref = w_ref / w_ref.sum(dim=0)
        ref = (pi * w_ref.unsqueeze(-1)).sum(dim=0).bfloat16()
        torch.npu.synchronize()
        return (o_pto.float() - ref.float()).abs().max().item()

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=0.02)
