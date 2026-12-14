import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""kernel_cap.py —— mla_latent_norm_rope_concat2 (subgraph, capture 档 T=192)

挂点: vllm-ascend/models/deepseek_v41/model.py (decode 段 MLA 的 per-layer
kv 侧准备链):
    latent    = kv_a_norm(latent_raw)               # RMSNorm
    k_rope    = rope_apply(k_in, cos, sin)          # half-split rotary
    kv 写三端口: norm 段 / rope_lo 段 / rope_hi 段   (等价 kv_cache 写端口)

本核一次 launch 完成三段:
  (1) RMSNorm(latent, w)  (fp32 归约 + 权重缩放)
  (2) half-split rotary 应用到 k_in (拆成 k_lo / k_hi 两张输入, 免切片)
  (3) 三段分别整张写 o_norm / o_lo / o_hi (等价 kv-cache 三写端口, 免大张量切片赋值)
数值口径与 CANN rms_norm(eps=1e-6) + torch rope 一致。
"""
import torch
import torch_npu
import pypto

import cap_bench_lib

T = 192               # 满批 decode 捕获档 (32 seq × 6 tok)
LAT = 512             # MLA latent (kv_lora_rank=512)
ROPE = 64             # qk_rope_head_dim
HALF = ROPE // 2      # 32
EPS = 1e-6


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def latent_norm_rope_split(x: pypto.Tensor((T, LAT), pypto.DT_BF16),
                           w: pypto.Tensor((LAT,), pypto.DT_BF16),
                           k_lo: pypto.Tensor((T, HALF), pypto.DT_BF16),
                           k_hi: pypto.Tensor((T, HALF), pypto.DT_BF16),
                           cos: pypto.Tensor((T, HALF), pypto.DT_FP32),
                           sin: pypto.Tensor((T, HALF), pypto.DT_FP32),
                           o_norm: pypto.Tensor((T, LAT), pypto.DT_BF16),
                           o_lo: pypto.Tensor((T, HALF), pypto.DT_BF16),
                           o_hi: pypto.Tensor((T, HALF), pypto.DT_BF16)):
    # ---- (1) RMSNorm(latent, w): 全 fp32 归约, 整张写 o_norm ----
    pypto.set_vec_tile_shapes(4, 512)
    xf = pypto.cast(x, pypto.DT_FP32)                    # (T, LAT) fp32
    sq = pypto.mul(xf, xf)
    ms = pypto.mul(pypto.sum(sq, -1), 1.0 / LAT)         # (T,)
    rstd = pypto.rsqrt(pypto.add(ms, EPS))               # (T,)
    rstd2 = pypto.reshape(rstd, (T, 1))                  # (T,1) 广播
    wf = pypto.cast(w, pypto.DT_FP32)                    # (LAT,)
    nrm = pypto.mul(pypto.mul(xf, rstd2), wf)            # (T, LAT) fp32
    o_norm[:] = pypto.cast(nrm, pypto.DT_BF16)

    # ---- (2) half-split rotary: k_lo/k_hi 已拆好, cos/sin 为 (T, HALF) ----
    pypto.set_vec_tile_shapes(4, 32)
    klo_f = pypto.cast(k_lo, pypto.DT_FP32)              # (T, HALF)
    khi_f = pypto.cast(k_hi, pypto.DT_FP32)              # (T, HALF)
    rot_lo = pypto.sub(pypto.mul(klo_f, cos), pypto.mul(khi_f, sin))
    rot_hi = pypto.add(pypto.mul(klo_f, sin), pypto.mul(khi_f, cos))
    o_lo[:] = pypto.cast(rot_lo, pypto.DT_BF16)
    o_hi[:] = pypto.cast(rot_hi, pypto.DT_BF16)


def _ref_split(x, w, k_lo, k_hi, cos, sin):
    xf = x.float()
    ms = (xf * xf).mean(-1, keepdim=True)
    rstd = torch.rsqrt(ms + EPS)
    normed = (xf * rstd * w.float()).to(torch.bfloat16)
    klo = k_lo.float()
    khi = k_hi.float()
    rot_lo = (klo * cos - khi * sin).to(torch.bfloat16)
    rot_hi = (klo * sin + khi * cos).to(torch.bfloat16)
    return normed, rot_lo, rot_hi


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)
    x = torch.randn(T, LAT, dtype=torch.bfloat16).npu()
    w = torch.randn(LAT, dtype=torch.bfloat16).npu()
    k_lo = torch.randn(T, HALF, dtype=torch.bfloat16).npu()
    k_hi = torch.randn(T, HALF, dtype=torch.bfloat16).npu()

    # rope 表: 捕获期固定 position 档, 每行相同 -> 直接展开成 (T, HALF)
    ang = torch.arange(HALF, dtype=torch.float32) * 0.01
    cos1 = torch.cos(ang).view(1, HALF).repeat(T, 1).npu()
    sin1 = torch.sin(ang).view(1, HALF).repeat(T, 1).npu()

    o_norm = torch.zeros(T, LAT, dtype=torch.bfloat16).npu()
    o_lo = torch.zeros(T, HALF, dtype=torch.bfloat16).npu()
    o_hi = torch.zeros(T, HALF, dtype=torch.bfloat16).npu()

    def pto_fn():
        latent_norm_rope_split(x, w, k_lo, k_hi, cos1, sin1, o_norm, o_lo, o_hi)

    def cann_fn():
        # 三段 CANN 调用链: rms_norm + rope(torch 组合) + 写三端口
        xf = x.float()
        ms = (xf * xf).mean(-1, keepdim=True)
        rstd = torch.rsqrt(ms + EPS)
        normed = (xf * rstd * w.float()).to(torch.bfloat16)
        klo = k_lo.float()
        khi = k_hi.float()
        o_norm[:, :] = normed
        o_lo[:, :] = (klo * cos1 - khi * sin1).to(torch.bfloat16)
        o_hi[:, :] = (klo * sin1 + khi * cos1).to(torch.bfloat16)

    def check_fn():
        pto_fn()
        torch.npu.synchronize()
        ref = _ref_split(x.cpu(), w.cpu(), k_lo.cpu(), k_hi.cpu(),
                         cos1.cpu(), sin1.cpu())
        ref_norm = ref[0].npu()
        ref_lo = ref[1].npu()
        ref_hi = ref[2].npu()
        torch.npu.synchronize()
        d1 = (o_norm.float() - ref_norm.float()).abs().max().item()
        d2 = (o_lo.float() - ref_lo.float()).abs().max().item()
        d3 = (o_hi.float() - ref_hi.float()).abs().max().item()
        return max(d1, d2, d3)

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=0.05)
