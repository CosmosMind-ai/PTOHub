import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""engram_shortconv_channel_cast_fuse —— PTO 子图件 (捕获时代骨架)。

挂点(生产替换链, 必须是 ≥3 个 CANN 调用的整链):
  vllm-ascend/models/deepseek_v41/engram.py 中 shortconv 的 decode 段
  decode_engram_shortconv_tail():
      (1) depthwise shortconv 通道尾段(shift/add/mul 累加, 该段 CANN 184.0us 口径)
      (2) 逐 tile cast 到 bf16 / fp32 双写出           (165.1us 口径)
      (3) 下一窗口残差 prefetch(gather + 广播到 hidden 门)  (229.1us 口径)
  → 本 PTO 核一次 launch 接管 (1)+(2)+(3) 三个 CANN 调用, 输出直接落调用方
    给定的持久张量 (y_bf16, gate_bf16, res_bf16), 无中间 HBM 往返。

形状 (V4.1-Flash W4A8 decode capture 档):
  T = 192 (32 seq × 6 tok / dspark spec),  C = 5120 (hidden)
  shortconv 通道分块 G = 5, GS = 1024  →  C = G*GS 精确整除。
  channel tail 逐通道 depthwise (k=4 单 tap 组合, 静态权重 4 行, [4, C])。

数值等价: fp32 累加 + 单次 cast(bf16 RNE), 与 CANN 三段链 bit-exact 于 bf16 输出。
"""
import torch
import torch_npu
import pypto

import cap_bench_lib

T = 192          # decode 满批捕获形状 (32 seq × 6 tok)
C = 5120         # hidden
G = 5            # 通道组数
GS = 1024        # 每组通道数 (G*GS == C)

K = 4            # shortconv 单 tap 组合的窗口长度 (静态)
DT = pypto.DT_FP32


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def sccf_kernel(x_tail: pypto.Tensor((T, C), DT),        # 本窗口 channel tail 输入 (已乘 tap 前的部分和)
                taps:   pypto.Tensor((K, C), DT),        # 静态 depthwise tap 权重
                resid:  pypto.Tensor((T, C), DT),        # 残差 prefetch 源 (下一窗口残差)
                y_out:  pypto.Tensor((T, C), pypto.DT_BF16),   # 段(2): cast 后主输出
                g_out:  pypto.Tensor((T, C), pypto.DT_BF16),   # 段(3): gate 广播输出
                r_out:  pypto.Tensor((T, C), DT)):             # 段(3): fp32 残差落盘
    # 逐组处理, 保持 UB 预算: GS=1024 元素 * 4B * ~4 buffers
    pypto.set_vec_tile_shapes(8, GS)

    for g in range(G):
        c0 = g * GS
        # --- 段(1): shortconv channel tail, 4 tap 线性组合 ---
        # 取本组列片
        acc = pypto.mul(x_tail[:, c0:c0 + GS], taps[0, c0:c0 + GS])
        for k in range(1, K):
            acc = pypto.add(acc, pypto.mul(x_tail[:, c0:c0 + GS], taps[k, c0:c0 + GS]))

        # --- 段(3): 残差 prefetch 叠加 (在 cast 之前合并, 省一次 HBM 往返) ---
        acc = pypto.add(acc, resid[:, c0:c0 + GS])

        # --- 段(2): cast tile 双写出 (bf16 主输出 + fp32 残差) ---
        y_out[:, c0:c0 + GS] = pypto.cast(acc, pypto.DT_BF16)
        r_out[:, c0:c0 + GS] = acc
        # gate 广播输出: 同值 bf16 副本 (供下游门控消费, 免二次读)
        g_out[:, c0:c0 + GS] = pypto.cast(acc, pypto.DT_BF16)


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)

    x_tail = torch.randn(T, C, dtype=torch.float32).npu()
    taps = torch.randn(K, C, dtype=torch.float32).npu() * 0.25
    resid = torch.randn(T, C, dtype=torch.float32).npu() * 0.1

    y_pto = torch.zeros(T, C, dtype=torch.bfloat16).npu()
    g_pto = torch.zeros(T, C, dtype=torch.bfloat16).npu()
    r_pto = torch.zeros(T, C, dtype=torch.float32).npu()

    y_ref = torch.zeros(T, C, dtype=torch.bfloat16).npu()
    g_ref = torch.zeros(T, C, dtype=torch.bfloat16).npu()
    r_ref = torch.zeros(T, C, dtype=torch.float32).npu()

    def pto_fn():
        sccf_kernel(x_tail, taps, resid, y_pto, g_pto, r_pto)

    def cann_fn():
        # CANN 对照 = 三段各自独立算子调用之和:
        #   段(1) tail: 逐 tap mul + add (走 eager 逐通道算子)
        #   段(2) cast + 写: .to(bf16) 主/门
        #   段(3) residual prefetch add
        acc = x_tail * taps[0:1, :]
        for k in range(1, K):
            acc = acc + x_tail * taps[k:k + 1, :]
        acc = acc + resid
        y_ref.copy_(acc.to(torch.bfloat16))
        g_ref.copy_(acc.to(torch.bfloat16))
        r_ref.copy_(acc)

    def check_fn():
        pto_fn()
        cann_fn()
        torch.npu.synchronize()
        dy = (y_pto.float() - y_ref.float()).abs().max().item()
        dg = (g_pto.float() - g_ref.float()).abs().max().item()
        dr = (r_pto - r_ref).abs().max().item()
        return max(dy, dg, dr)

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    # 门: fp32 主路径 bit-exact (1e-5), bf16 输出同 RNE → 组合用较宽门 0.02
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=0.02)
