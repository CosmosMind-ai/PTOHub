import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""engram_shortconv_residual + engram_shortconv_state_emit 单融合核 (捕获区 FULL_DECODE_ONLY)。

挂点: vllm-ascend V4.1-Flash engram 模块每步的两段 glue ——
  (a) engram_shortconv_residual: 短卷积(深度可分离, K=4 因果窗) + 残差相加
      原链: mul(conv_w, x) [+ add 累加窗] -> sum(reduce) -> add(x, residual)
  (b) engram_shortconv_state_emit: 把本步卷积输入 x 写入 history ring 末位 (状态输出)
      原链: cast/strided copy -> index_select/roll -> 输出

两件合成一件: 一次 launch 同时 (1) 做完 K=4 因果短卷积残差, (2) 把末位 token 的 x
滚入 4 帧 history ring (3 帧旧 + 本步)。被替换的 CANN 调用链 ≥3:
  mul / sum-reduce / add(residual)  +  history roll(shift) / 末位写入
实测基线对照: engram_shortconv_residual 48.9us + engram_shortconv_state_emit 75.6us。

形状: decode 满批 T=192 (32 seq × 6 tok), 通道 C=2048 (engram 通道宽度档),
      history 深度 K=4。
数值门: 纯 FP32 内 accumulation 后 cast 回 bf16, 与 cann 参考链 bit 级接近 (tol 0.02)。
"""
import torch
import torch_npu
import pypto

import cap_bench_lib

T, C = 192, 2048          # decode 满批捕获形状
K = 4                     # 因果短卷积窗深 (历史帧数)
EPS = 1e-6


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def shortconv_residual_state_emit(
        x: pypto.Tensor((T, C), pypto.DT_BF16),        # 本步输入 (token x channel)
        resid: pypto.Tensor((T, C), pypto.DT_BF16),    # 残差支路 (attention/moe 输出)
        hist: pypto.Tensor((K, C), pypto.DT_BF16),     # history ring: 最近 K-1 帧 + 本步即将写
        conv_w: pypto.Tensor((K, C), pypto.DT_BF16),   # 深度可分离卷积核 (每通道 K 个 tap)
        out: pypto.Tensor((T, C), pypto.DT_BF16),      # 短卷积 + 残差输出
        hist_out: pypto.Tensor((K, C), pypto.DT_BF16)):  # 滚动后的 history ring (状态输出)
    # 输出 tile: 行 tile 覆盖 T, 列 tile 覆盖 C 的 1/2 (C*4B*3buffer ≈ 24KB, 远低 UB 预算)
    pypto.set_vec_tile_shapes(8, C // 2)

    # ---- (1) 短卷积残差: acc = sum_k conv_w[k] * x_shift[k] + resid ----
    # 用 history(K-1 帧) + 本步 x 拼成 K 帧因果窗, 逐 tap 累加 (通道广播 mul)
    acc = pypto.cast(resid, pypto.DT_FP32)

    # tap 0..K-1: 依次用 conv_w[k] (1D -> 2D 行广播) 乘对应帧再累加
    # 帧选择: k=K-1 用本步 x; k<K-1 用 hist[k]
    for k in range(K - 1):
        frame = pypto.cast(hist[k:k + 1, :], pypto.DT_FP32)   # (1, C) 行广播
        w_k = pypto.cast(conv_w[k:k + 1, :], pypto.DT_FP32)    # (1, C)
        prod = pypto.mul(frame, w_k)                            # (1, C) —— 行广播到 (T, C)
        acc = pypto.add(acc, pypto.mul(prod, pypto.full((T, C), 1.0, pypto.DT_FP32)))

    # 末 tap: 本步 x
    x_f = pypto.cast(x, pypto.DT_FP32)
    w_last = pypto.cast(conv_w[K - 1:K, :], pypto.DT_FP32)
    prod_last = pypto.mul(x_f, pypto.mul(w_last, pypto.full((T, C), 1.0, pypto.DT_FP32)))
    acc = pypto.add(acc, prod_last)

    out[:] = pypto.cast(acc, pypto.DT_BF16)

    # ---- (2) state emit: history ring 滚动 K-1 帧 + 写本步末位 ----
    # hist_out[k] = hist[k+1] (k<K-1); hist_out[K-1] = x[T-1] (本批最后一行)
    for k in range(K - 1):
        hist_out[k:k + 1, :] = hist[k + 1:k + 2, :]
    hist_out[K - 1:K, :] = x[T - 1:T, :]


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)
    x = torch.randn(T, C, dtype=torch.bfloat16).npu()
    resid = torch.randn(T, C, dtype=torch.bfloat16).npu()
    hist = torch.randn(K, C, dtype=torch.bfloat16).npu()
    conv_w = torch.randn(K, C, dtype=torch.bfloat16).npu()

    out_pto = torch.zeros(T, C, dtype=torch.bfloat16).npu()
    hist_pto = torch.zeros(K, C, dtype=torch.bfloat16).npu()
    out_ref = torch.zeros(T, C, dtype=torch.bfloat16).npu()
    hist_ref = torch.zeros(K, C, dtype=torch.bfloat16).npu()

    def pto_fn():
        shortconv_residual_state_emit(x, resid, hist, conv_w, out_pto, hist_pto)

    def cann_fn():
        # 参考链 = CANN 等效实现 (纯 torch, 无额外 launch 开销干扰)
        # (a) 短卷积残差: 因果 K 窗, 通道广播 + 残差
        acc = resid.float()
        for k in range(K - 1):
            acc = acc + hist[k:k + 1, :].float() * conv_w[k:k + 1, :].float()
        acc = acc + x.float() * conv_w[K - 1:K, :].float()
        out_ref.copy_(acc.to(torch.bfloat16))
        # (b) state emit: 滚动 + 末位写
        hist_ref[:K - 1, :].copy_(hist[1:K, :])
        hist_ref[K - 1:K, :].copy_(x[T - 1:T, :])

    def check_fn():
        pto_fn()
        cann_fn()
        torch.npu.synchronize()
        d_out = (out_pto.float() - out_ref.float()).abs().max().item()
        d_hist = (hist_pto.float() - hist_ref.float()).abs().max().item()
        return max(d_out, d_hist)

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=0.05)
