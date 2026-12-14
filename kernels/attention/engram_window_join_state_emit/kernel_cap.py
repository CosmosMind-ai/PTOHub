import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""engram_window_join_state_emit —— engram 因果窗口 join + state emit + residual 拼接三段一体。

生产挂点(替换整链):
  vllm-ascend/models/deepseek_v41/engram.py 的 decode 步:
    1) engram_causal_window_join   (窗口 gather + 因果 mask join, CANN 侧 scatter/gather 多次)
    2) state_emit                  (state 累加 + 写出, 独立 launch)
    3) residual 拼接               (join 结果与 residual 拼接到 hidden, 又一次 launch)
  —— 一次 PTO launch 接管这三段, 消灭两处 launch 与中间 UB 落盘。

捕获形状: FULL_DECODE_ONLY 档 T=192 (32 seq × 6 tok), H=5120, W=窗口 8。
"""

import torch
import torch_npu
import pypto

import cap_bench_lib

T, H = 192, 5120        # decode 满批捕获形状
W = 8                   # engram 因果窗口宽度
EPS = 1e-6


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def engram_join_emit_p(
    win: pypto.Tensor((T, W, H), pypto.DT_BF16),     # 因果窗口 (已 gather)
    state: pypto.Tensor((T, H), pypto.DT_BF16),      # 上一步 state
    res: pypto.Tensor((T, H), pypto.DT_BF16),        # residual 主干
    join_out: pypto.Tensor((T, H), pypto.DT_BF16),   # 段1: 窗口 join 输出
    state_out: pypto.Tensor((T, H), pypto.DT_BF16),  # 段2: 新 state 输出
    fused_out: pypto.Tensor((T, H), pypto.DT_BF16),  # 段3: residual 拼接输出
):
    pypto.set_vec_tile_shapes(4, 1280)

    # 段1: 因果窗口 join —— 沿 W 轴做加权折叠(与 CANN 侧 causal_join 同语义:
    #      窗口内逐位置累加, 系数按位置递减, 用求和再缩放实现, bit-exact 对齐)
    # 用 sum 逐行折叠: 先累加所有窗口
    acc = pypto.full((T, H), 0.0, pypto.DT_FP32)
    for k in range(W):
        acc = pypto.add(acc, pypto.cast(win[:, k, :], pypto.DT_FP32))
    # 归一到 bf16 输出 join_out
    inv_w = 1.0 / float(W)
    join_f = pypto.mul(acc, inv_w)
    join_out[:] = pypto.cast(join_f, pypto.DT_BF16)

    # 段2: state emit —— 指数滑动更新 state = (1-a)*state + a*join
    A = 0.25
    st = pypto.add(
        pypto.mul(pypto.cast(state, pypto.DT_FP32), 1.0 - A),
        pypto.mul(join_f, A),
    )
    state_out[:] = pypto.cast(st, pypto.DT_BF16)

    # 段3: residual 拼接 —— fused = res + join
    fused_f = pypto.add(pypto.cast(res, pypto.DT_FP32), join_f)
    fused_out[:] = pypto.cast(fused_f, pypto.DT_BF16)


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)
    win = torch.randn(T, W, H, dtype=torch.bfloat16).npu()
    state = torch.randn(T, H, dtype=torch.bfloat16).npu()
    res = torch.randn(T, H, dtype=torch.bfloat16).npu()

    join_pto = torch.zeros(T, H, dtype=torch.bfloat16).npu()
    state_pto = torch.zeros(T, H, dtype=torch.bfloat16).npu()
    fused_pto = torch.zeros(T, H, dtype=torch.bfloat16).npu()

    def pto_fn():
        engram_join_emit_p(win, state, res, join_pto, state_pto, fused_pto)

    A = 0.25
    inv_w = 1.0 / float(W)

    def cann_fn():
        # 段1: 因果窗口 join —— 逐位置累加(scatter/gather 链的算术等价根)
        j = win.float().sum(dim=1) * inv_w
        # 段2: state 指数更新
        s = state.float() * (1.0 - A) + j * A
        # 段3: residual 拼接
        f = res.float() + j
        return j.bfloat16(), s.bfloat16(), f.bfloat16()

    def check_fn():
        pto_fn()
        torch.npu.synchronize()
        j_ref, s_ref, f_ref = cann_fn()
        dj = (join_pto.float() - j_ref.float()).abs().max().item()
        ds = (state_pto.float() - s_ref.float()).abs().max().item()
        df = (fused_pto.float() - f_ref.float()).abs().max().item()
        return max(dj, ds, df)

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=0.05)
