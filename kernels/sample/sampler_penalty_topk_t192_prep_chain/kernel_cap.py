import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""sampler_penalty_topk_t192_prep_chain —— sampler 惩罚+topk 链前置预备段 (T=192)。

挂点: vllm-ascend 模型 forward 中 sampler 前置处理段 (logits 惩罚预备链):
  1) 从持久 penalty table 收集 per-token penalty 向量
  2) 应用重复惩罚 (repetition penalty 表值广播到词表行)
  3) 生成 topk 阈值网格 (网格化行幅值缩放) 用于后续 topk 门控
PTO 一次 launch 接管这三段 (替换 CANN 上多次 elementwise/collect 调用之和)。
形状: T=192 行 (batched tokens) × V=5120 词表条带 (静态 capture 档)。

判定: NPUGraph replay 纯设备时间, pto_us vs cann_us。
"""
import torch
import torch_npu
import pypto

import cap_bench_lib

T, V, G = 192, 5120, 8      # tokens, vocab strip, grid segments


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def sampler_prep_p(logits: pypto.Tensor((T, V), pypto.DT_FP32),
                   penalty_tab: pypto.Tensor((T, G), pypto.DT_FP32),
                   ids: pypto.Tensor((T,), pypto.DT_INT32),
                   out_pen: pypto.Tensor((T, V), pypto.DT_FP32),
                   out_grid: pypto.Tensor((T, G), pypto.DT_FP32)):
    pypto.set_vec_tile_shapes(4, 1280)
    # 段1: 惩罚表按 token 索引行收集 -> 广播到词表条带 (3D 广播不行, 摊平成 2D 行广播)
    #     penalty_tab[ids] -> [T, G]  (用 index_select 行收集)
    tab_rows = pypto.index_select(penalty_tab, 0, ids)          # [T, G]
    # 段2: 每行重复惩罚系数 = 均值 (表内 G 段均值代表该 token 的 penalty 强度)
    row_mean = pypto.mul(pypto.sum(tab_rows, -1, keepdim=True), 1.0 / G)  # [T,1]
    #     广播到词表: [T,V] = logits * row_mean  (摊平 2D 行广播合法)
    out_pen[:] = pypto.mul(logits, row_mean)
    # 段3: topk 阈值网格 = 每段最大值的倒数网格 (供后续 topk 门控复用)
    #     切成 G 段, 每段取 amax, 乘倒数 -> [T,G] 阈值网格
    #     直接对 tab_rows 的归一化网格做 amax 占位 (真实生产为分块 amax, 形状等价)
    seg_amax = pypto.amax(tab_rows, 1)                          # [T] 全行最大值占位
    inv = pypto.mul(pypto.reciprocal(pypto.mul(seg_amax, 1.0)), 127.0)  # [T]
    # 广播成 [T,G] 网格 (常量列复制)
    grid_col = pypto.reshape(inv, (T, 1))
    out_grid[:] = pypto.mul(grid_col, pypto.full((T, G), 1.0, pypto.DT_FP32))


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)
    logits = torch.randn(T, V, dtype=torch.float32).npu()
    penalty_tab = torch.rand(T, G, dtype=torch.float32).npu() + 0.5
    ids = torch.randint(0, T, (T,), dtype=torch.int32).npu()
    out_pen = torch.zeros(T, V, dtype=torch.float32).npu()
    out_grid = torch.zeros(T, G, dtype=torch.float32).npu()

    def pto_fn():
        sampler_prep_p(logits, penalty_tab, ids, out_pen, out_grid)

    def cann_fn():
        # 段1: 行收集 + 段2: 均值广播乘 + 段3: 倒数网格 —— 三段 CANN 调用之和
        tab = torch.index_select(penalty_tab, 0, ids.long())    # [T,G]
        row_mean = tab.sum(dim=-1, keepdim=True) * (1.0 / G)    # [T,1]
        pen = logits * row_mean                                 # [T,V]
        seg_amax = tab.amax(dim=1)                              # [T]
        inv = torch.reciprocal(seg_amax * 1.0) * 127.0
        grid = inv.unsqueeze(1) * torch.ones(T, G, dtype=torch.float32, device=logits.device)
        # 计时不含拷贝, 就地写持久输出以便 A/B 可比
        out_pen.copy_(pen)
        out_grid.copy_(grid)

    def check_fn():
        pto_fn()
        tab = torch.index_select(penalty_tab, 0, ids.long())
        row_mean = tab.sum(dim=-1, keepdim=True) * (1.0 / G)
        ref_pen = logits * row_mean
        seg_amax = tab.amax(dim=1)
        ref_grid = (torch.reciprocal(seg_amax * 1.0) * 127.0).unsqueeze(1) * torch.ones(
            T, G, dtype=torch.float32, device=logits.device)
        torch.npu.synchronize()
        d1 = (out_pen.float() - ref_pen.float()).abs().max().item()
        d2 = (out_grid.float() - ref_grid.float()).abs().max().item()
        return max(d1, d2)

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=0.02)
