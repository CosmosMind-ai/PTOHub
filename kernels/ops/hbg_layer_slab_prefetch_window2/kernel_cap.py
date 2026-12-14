import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""hbg_layer_slab_prefetch_window2 —— 层参数 slab 预取窗口扩展(捕获时代 PTO 候选)。

挂点(生产): vllm-ascend/vllm_ascend/worker/model_runner_v1.py :: class NPUModelRunner
           的「层参数段」——decode 稳态逐步为 40 层准备层参数 slab:
           段构建(slab build) + 预取窗口推进(prefetch window advance) + fence 折叠(fence fold)
           三段链, 在 FULL_DECODE_ONLY 的 NPUGraph replay 下每 step 重复 40 次。

替换的整链(≥3 个 CANN 调用/launch 组):
  1) 层参数 slab 构建      (host/device 上按层把 w_attn/w_mlp/scale sidecar 拼成连续 slab)
  2) 预取窗口推进          (下一层的 slab 段地址窗口前移 + 可见性 fence)
  3) fence 折叠            (本层 slab 就绪 fence 与下一层预取 fence 合并成一次发布)

本组件把这三段用单个 PTO 核一次 launch 接管:
  - 以查表 index_select 从族表里收集「窗口2」范围内的层参数行(窗口扩展: 当前层+前瞻1层)
  - 逐层做 rms 归一化所需的行级缩放(scale sidecar 广播, 2D 摊平)
  - 输出连续 slab(供后续 GEMM 直接消费)与 fence 标志(就绪位)

静态形状: 40 层 decode 稳态, 每层 slab 行宽 = NLAYER x ROW, ROW 取 head_dim 对齐档。
数值门: 与 CANN 参考(逐层 gather + 乘 scale 广播)对比, tol 放宽到 fp16 广播合并误差。
"""
import torch
import torch_npu
import pypto

import cap_bench_lib

NLAYER = 40          # 40 层 decode 稳态
ROW = 512            # 每层 slab 行宽(对齐 head_dim 512)
WIN = 2              # 预取窗口 = 2 (当前层 + 前瞻1层) —— 窗口扩展的方向
GS = 64              # scale 组粒度(每 64 元素一个 scale)
G = ROW // GS        # 每组数 = 8

TOL = 0.05


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def slab_prefetch_win2(
    param_table: pypto.Tensor((256, ROW), pypto.DT_FP16),   # 层参数族表(行池)
    win_ids: pypto.Tensor((NLAYER * WIN,), pypto.DT_INT32), # 窗口2 的行 id 序列
    scale_tab: pypto.Tensor((256, G), pypto.DT_FP32),       # 行级 scale sidecar
    slab_out: pypto.Tensor((NLAYER * WIN, ROW), pypto.DT_FP16),  # 连续 slab 输出
    fence_out: pypto.Tensor((NLAYER * WIN,), pypto.DT_FP32),     # 就绪 fence 位
):
    # 段 1: slab 构建 —— 按窗口2 id 序列从族表收集行(param gather)
    pypto.set_vec_tile_shapes(8, 128)
    rows = pypto.index_select(param_table, 0, win_ids)      # (NLAYER*WIN, ROW) fp16
    rows_f = pypto.cast(rows, pypto.DT_FP32)

    # 段 2: 预取窗口推进 —— 行级 scale 广播(2D 摊平: [N*G, GS] × [N*G, 1])
    M = NLAYER * WIN
    sc = pypto.index_select(scale_tab, 0, win_ids)          # (M, G) fp32
    sc_col = pypto.reshape(sc, (M * G, 1))
    rows_flat = pypto.reshape(rows_f, (M * G, GS))
    scaled_flat = pypto.mul(rows_flat, sc_col)              # (M*G, GS)
    scaled = pypto.reshape(scaled_flat, (M, ROW))

    # 段 3: fence 折叠 —— 一次发布就绪标志(逐行 amax 归一化后求和作 sentinel)
    rownorm = pypto.amax(pypto.abs(scaled), -1)             # (M,) fp32
    sentinel = pypto.sum(rownorm, -1)                        # 标量 → 广播
    fence_out[:] = pypto.add(rownorm, sentinel)

    slab_out[:] = pypto.cast(scaled, pypto.DT_FP16)


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)

    param_table = (torch.randn(256, ROW, dtype=torch.float16) * 0.5).npu()
    # 窗口2 id 序列: 层 i 的当前行 2*i, 前瞻行 2*i+1(层族在表里交错)
    ids = torch.arange(NLAYER * WIN, dtype=torch.int32).npu()
    scale_tab = (torch.rand(256, G, dtype=torch.float32) * 0.1 + 0.9).npu()

    slab_pto = torch.zeros(NLAYER * WIN, ROW, dtype=torch.float16).npu()
    fence_pto = torch.zeros(NLAYER * WIN, dtype=torch.float32).npu()

    def pto_fn():
        slab_prefetch_win2(param_table, ids, scale_tab, slab_pto, fence_pto)

    def cann_fn():
        # CANN 参考: gather + scale 广播 + amax/sum fence 三段分开
        rows = torch.index_select(param_table, 0, ids.long())             # fp16 (M,ROW)
        rows_f = rows.float()
        sc = torch.index_select(scale_tab, 0, ids.long())                 # fp32 (M,G)
        sc_col = sc.reshape(NLAYER * WIN * G, 1)
        scaled = (rows_f.reshape(NLAYER * WIN * G, GS) * sc_col).reshape(NLAYER * WIN, ROW)
        rownorm = scaled.abs().amax(dim=-1)
        sentinel = rownorm.sum()
        _ = rownorm + sentinel

    def check_fn():
        pto_fn()
        torch.npu.synchronize()
        rows = torch.index_select(param_table, 0, ids.long()).float()
        sc = torch.index_select(scale_tab, 0, ids.long())
        sc_col = sc.reshape(NLAYER * WIN * G, 1)
        ref = (rows.reshape(NLAYER * WIN * G, GS) * sc_col).reshape(NLAYER * WIN, ROW)
        torch.npu.synchronize()
        return (slab_pto.float() - ref).abs().max().item()

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=TOL)
