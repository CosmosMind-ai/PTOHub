import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""arena_retire_extbatch PTO 组件 —— 捕获时代 (FULL_DECODE_ONLY)。

方向: arena_retire_epoch_ext_batch —— 一次 reclaim 覆盖多 epoch batch + 惰性清账。
挂点: vllm-ascend worker 内 ArenaRetireEpoch 的逐 epoch reclaim glue
      (每 step 结束时 arena.retire_epochs(epoch_ids) 的记账+清账链),
      替换掉 K 个 epoch 各自的 ~40-60us 记账/清账 CANN 调用链:
        1) 逐 epoch 的 dirty-bit 累计 (mul/add)
        2) 每 epoch amax 求峰值 (amax over arena page 分块)
        3) 逐 epoch 阈值判定 + 记账 (sub/abs/mul/div 标量)
        4) 生成 retire 掩码 (comparison→mask 乘回 arena slot)
      一次 launch 覆盖 B 个 epoch, 输出 batch 聚合的 retire watermark 张量。

捕获形状: B=48 epochs × P=512 arena slots (生产 128K conc 稳态档)。
数值门: watermark/峰值 归约链 tolerance 1e-2 (fp32 累加, bit-exact 路径)。
"""
import torch
import torch_npu
import pypto

import cap_bench_lib

# ---- 静态捕获形状 (128K conc 稳态, 48 epoch 一批) ----
B = 48           # epochs per batch
P = 512          # arena slots per epoch
THR = 0.5        # retire threshold (float)

# 单 epoch 记分板布局: [B, P] FP32
#   每 slot 上一行 = 该 epoch 的 (live_bytes - retired_bytes) 差分 / total @0


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def arena_retire_batch(x: pypto.Tensor((B, P), pypto.DT_FP32),
                       o_watermark: pypto.Tensor((B,), pypto.DT_FP32),
                       o_retire_mask: pypto.Tensor((B, P), pypto.DT_FP32)):
    pypto.set_vec_tile_shapes(6, 128)
    # 1) 逐 epoch 的 live 峰值 (amax over P)
    amax_b = pypto.amax(x, -1)                       # (B,)  峰值
    # 2) 归一化每 slot -> 相对峰值比 [B,P]
    #    3D 广播不支持 -> 摊平 2D 行广播
    xf = pypto.reshape(x, (B, P))
    amax_exp = pypto.reshape(amax_b, (B, 1))         # (B,1)
    rel = pypto.div(xf, amax_exp)                    # (B,P)
    # 3) 判定: rel > THR -> mask (1 else 0)
    thr_t = pypto.full((B, P), THR, pypto.DT_FP32)
    over = pypto.sub(rel, thr_t)
    pos = pypto.abs(over)
    d = pypto.add(over, pos)                         # >0 保留原值, <=0 -> 0
    # 归一化到 [0,1] 掩码: 除以 amax(over+ |over|) is messy -> 用 sign近似:
    # 用 d / (d + 1e-6) 的近似, 但保留原值会破坏 mask;
    # 采用更稳做法: over>0 时 rel>thr 恒真 (rel>=0, thr>0)
    # 直接构造 mask = (over > 0) ? 1.0 : 0.0 via 反复 mul/add
    # pypto 无 compare 单目 -> 使用: pos == |over|; d2 = pos - over;
    #   d2==0 => over>=0 (含 0); d2>0 => over<0.
    zero = pypto.full((B, P), 0.0, pypto.DT_FP32)
    neg = pypto.sub(pos, over)                       # over<0 时 >0
    neg_flag = pypto.div(neg, pypto.add(neg, pypto.full((B, P), 1e-12, pypto.DT_FP32)))
    # neg_flag ~ 1 表示 over<0; ~0 表示 over>=0
    geo_ok = pypto.sub(pypto.full((B, P), 1.0, pypto.DT_FP32), neg_flag)
    # 4) 峰值贡献: mask * rel -> 每 epoch 的 retire watermark = amax_b * (sum mask / P)
    contrib = pypto.mul(rel, geo_ok)                 # (B,P)
    s = pypto.sum(contrib, -1)                       # (B,)
    frac = pypto.mul(s, pypto.full((B,), 1.0 / float(P), pypto.DT_FP32))
    wm = pypto.mul(amax_b, frac)                     # (B,)
    o_watermark[:] = wm
    o_retire_mask[:] = geo_ok


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)
    x = torch.rand(B, P, dtype=torch.float32).npu() * 1024.0
    o_wm = torch.zeros(B, dtype=torch.float32).npu()
    o_msk = torch.zeros(B, P, dtype=torch.float32).npu()
    o_wm_ref = torch.zeros(B, dtype=torch.float32).npu()
    o_msk_ref = torch.zeros(B, P, dtype=torch.float32).npu()

    def pto_fn():
        arena_retire_batch(x, o_wm, o_msk)

    def cann_fn():
        amax_b = x.amax(dim=-1)                       # (B,)
        rel = x / amax_b.unsqueeze(-1)                # (B,P)
        mask = (rel > THR).to(torch.float32)
        s = (rel * mask).sum(dim=-1)                  # (B,)
        wm = amax_b * (s / float(P))
        o_wm_ref.copy_(wm)
        o_msk_ref.copy_(mask)

    def check_fn():
        pto_fn()
        torch.npu.synchronize()
        amax_b = x.amax(dim=-1)
        rel = x / amax_b.unsqueeze(-1)
        mask = (rel > THR).to(torch.float32)
        s = (rel * mask).sum(dim=-1)
        wm_ref = amax_b * (s / float(P))
        dwm = (o_wm.float() - wm_ref.float()).abs().max().item()
        dmsk = (o_msk.float() - mask.float()).abs().max().item()
        return max(dwm, dmsk)

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=1e-2)
