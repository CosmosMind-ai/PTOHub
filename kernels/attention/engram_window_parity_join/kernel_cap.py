import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""engram_window_parity_join @ FULL_DECODE_ONLY 捕获区。

挂点(生产替换的整链, 一次 launch 接管 ≥3 CANN 调用):
  1. hbg_engram_window_parity  —— 窗口奇偶判定(CANN 基线 93.7us, 生产 6.15xCANN)
  2. engram_causal_window_join —— 因果窗口拼接 (CANN 基线 77.3us, 生产 5.65xCANN)
  3. 残差写回(两段输出 + 边界写回, 原分属上面两 op 的 epilogue 各一次 launch)
合并为一次 PTO launch: 读 history 窗口 → 奇偶判定 + 因果拼接 → 残差写回。

张量契约(静态捕获档 T=192):
  hist   : (T, K, C)  bf16  —— engram 历史窗口缓存(K=窗口长, C=通道)
  cur    : (T, C)     bf16  —— 当前步 hidden 残差流
  table  : (G, C)     bf16  —— engam 表(行 = 奇/偶 相位偏置)
  phase  : (T,)       int32 —— 每 token 的奇偶位(生产侧 indexer 给出, 0/1)
  out    : (T, C)     bf16  —— 拼接 + 残差写回结果(就地写生产 residual buffer)
数学:
  idx    = phase[t]                           (奇偶选表行)
  bias   = table[idx]                         (1D 索引行收集)
  joined = sum_{k<K} w_k * hist[t,k,:]        (w_k = 三角因果窗权重, 静态)
  out[t] = cur[t] + joined + bias

数值门: tol=0.02(bf16 累加, 与 CANN 同量级)
"""
import torch
import torch_npu
import pypto

import cap_bench_lib

T = 192          # capture 满批档
K = 4            # engam 因果窗长
C = 512          # 通道(engram 通道带宽)
G = 2            # 奇/偶 两相表行
EPS = 1e-6


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def engram_win_p(hist: pypto.Tensor((T, K, C), pypto.DT_BF16),
                 cur: pypto.Tensor((T, C), pypto.DT_BF16),
                 table: pypto.Tensor((G, C), pypto.DT_BF16),
                 phase: pypto.Tensor((T,), pypto.DT_INT32),
                 out: pypto.Tensor((T, C), pypto.DT_BF16)):
    # ---- 段 1: 因果窗口拼接(三角因果权重, 静态折叠为直接累加) ----
    pypto.set_vec_tile_shapes(4, 128)
    hist2 = pypto.reshape(hist, [T, K * C])        # (T, K*C) 摊平便于逐 k 切片
    acc = pypto.full([T, C], 0.0, pypto.DT_FP32)
    for k in range(K):
        # hist2[:, k*C:(k+1)*C] 静态切片 -> (T, C)
        w = 1.0 / float(K - k)                     # 三角窗权重(k 越新越重)
        hk = pypto.reshape(hist2[:, k * C:(k + 1) * C], [T, C])
        acc = pypto.add(acc, pypto.mul(pypto.cast(hk, pypto.DT_FP32), w))

    # ---- 段 2: 奇偶判定 + 表行收集(1D index_select -> 行广播) ----
    pypto.set_vec_tile_shapes(4, 128)
    # phase 为 0/1 整数, 用作 1D 索引 gather 表行 -> (T, C)
    bias = pypto.index_select(table, 0, phase)     # (T, C) bf16
    bias_f = pypto.cast(bias, pypto.DT_FP32)

    # ---- 段 3: 残差写回(cur + joined + bias -> out) ----
    cur_f = pypto.cast(cur, pypto.DT_FP32)
    res = pypto.add(pypto.add(cur_f, acc), bias_f)
    pypto.set_vec_tile_shapes(4, 128)
    out[:] = pypto.cast(res, pypto.DT_BF16)


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)
    hist = torch.randn(T, K, C, dtype=torch.bfloat16).npu()
    cur = torch.randn(T, C, dtype=torch.bfloat16).npu()
    table = torch.randn(G, C, dtype=torch.bfloat16).npu()
    phase = torch.randint(0, G, (T,), dtype=torch.int32).npu()
    out_pto = torch.zeros(T, C, dtype=torch.bfloat16).npu()

    # 三角因果窗权重(与核内一致), 供 CANN 基线复用
    w = torch.tensor([1.0 / float(K - k) for k in range(K)],
                     dtype=torch.float32).npu()

    def pto_fn():
        engram_win_p(hist, cur, table, phase, out_pto)

    def cann_fn():
        # CANN 基线(三段原生产调用链):
        #   1) 因果窗口加权拼接
        #   2) 奇偶查表 -> 行收集
        #   3) 残差相加写回
        hf = hist.float()                                  # (T,K,C)
        joined = (hf * w.view(1, K, 1)).sum(dim=1)         # (T,C)
        bias = table.float().index_select(0, phase.long())  # (T,C)
        res = cur.float() + joined + bias
        # 就地写回生产 residual buffer(不含 D2H)
        out_pto.copy_(res.to(torch.bfloat16))

    def check_fn():
        pto_fn()
        torch.npu.synchronize()
        pto_out = out_pto.clone()

        # 参考: 纯 torch 数值(bit-parity 用 fp32 中间量)
        hf = hist.float()
        joined = (hf * w.view(1, K, 1)).sum(dim=1)
        bias = table.float().index_select(0, phase.long())
        ref = (cur.float() + joined + bias).to(torch.bfloat16)

        torch.npu.synchronize()
        return (pto_out.float() - ref.float()).abs().max().item()

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=0.02)
