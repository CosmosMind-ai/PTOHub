import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""hbg_engram_window_parity_ext —— 两 step 批跨窗 engram parity 校验链 (FULL_DECODE_ONLY 捕获区)。

三段融合: 读(index_select) + parity(abs/sub/amax) + 回写(add), 单 kernel 覆盖 2 step 窗口。
修复: 去掉 0 维标量 FULL (ERR_PARAM_SHAPE_DIM_UNSUPPORTED), 回写段简化为同类型 BF16 加法。
"""
import torch
import torch_npu
import pypto

import cap_bench_lib

# ---- capture 档 (FULL_DECODE_ONLY, 2 step 批) ----
W = 2          # 窗口步数
S = 32         # 每步 token 行 (batch)
K = 6          # 每 token engram 槽
D = 512        # engram 表行宽 (bf16)
N = W * S * K  # 窗口总行 = 384

PAR_TOL = 1e-2


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def engram_window_parity_ext(
        table: pypto.Tensor((N, D), pypto.DT_BF16),      # 窗口读源 (engram bf16 表窗口)
        ids:   pypto.Tensor((N,), pypto.DT_INT32),        # 窗口行 id (持久)
        mask:  pypto.Tensor((N, D), pypto.DT_BF16),       # 上次回写的窗口状态
        score: pypto.Tensor((W,), pypto.DT_FP32),         # 每步 parity 分数
        out:   pypto.Tensor((N, D), pypto.DT_BF16)):      # 回写后的窗口
    # ---- 读段: 表窗口 gather (index_select 行收集) ----
    pypto.set_vec_tile_shapes(8, 128)
    g = pypto.index_select(table, 0, ids)                 # (N, D) bf16

    # ---- parity 段: 窗口读值 vs 存量 mask 的逐元素差 → 每步 amax 分数 ----
    pypto.set_vec_tile_shapes(8, 128)
    gf = pypto.cast(g, pypto.DT_FP32)
    mf = pypto.cast(mask, pypto.DT_FP32)
    d  = pypto.abs(pypto.sub(gf, mf))                     # (N, D) fp32
    dr = pypto.reshape(d, (W, S * K * D))                 # (W, S*K*D)
    pypto.set_vec_tile_shapes(1, 4096)
    step_amax = pypto.amax(dr, -1)                        # (W,) fp32

    pypto.set_vec_tile_shapes(1, 16)
    score[:] = step_amax

    # ---- 回写段: mask 吸收本窗口读值 (同类型 bf16 加法) ----
    pypto.set_vec_tile_shapes(8, 128)
    out[:] = pypto.add(mask, g)                           # (N, D) bf16


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)

    table = torch.randn(N, D, dtype=torch.bfloat16).npu()
    ids   = torch.randint(0, N, (N,), dtype=torch.int32).npu()
    mask  = torch.randn(N, D, dtype=torch.bfloat16).npu()

    score_pto = torch.zeros(W, dtype=torch.float32).npu()
    out_pto   = torch.zeros(N, D, dtype=torch.bfloat16).npu()

    def pto_fn():
        engram_window_parity_ext(table, ids, mask, score_pto, out_pto)

    def cann_fn():
        # 参考等价链: 读(gather) + parity(abs/sub/amax) + 回写(add) 三段
        g = torch.index_select(table, 0, ids.long())
        gf = g.float()
        mf = mask.float()
        d = (gf - mf).abs()
        dr = d.reshape(W, S * K * D)
        _ = dr.amax(dim=-1)                               # 计时占位
        _ = (mask + g)                                    # 回写段

    def check_fn():
        pto_fn()
        # 参考输出
        g = torch.index_select(table, 0, ids.long())
        score_ref = (g.float() - mask.float()).abs().reshape(W, S * K * D).amax(dim=-1)
        out_ref = (mask + g)
        torch.npu.synchronize()
        ds = (score_pto.float() - score_ref.float()).abs().max().item()
        do = (out_pto.float() - out_ref.float()).abs().max().item()
        return max(ds, do)

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=PAR_TOL)
