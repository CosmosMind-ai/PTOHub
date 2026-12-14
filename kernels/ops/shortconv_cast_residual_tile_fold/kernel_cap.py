import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""kernel_cap.py —— shortconv_cast_residual_tile_fold (修复版)。

失败原因: 原 kernel 里 `pypto.mul(x, w[:, 0:1])` 期望 (T,C) 与 (C,1) 广播,
但 PyPTO 前端在 static-shape 检查阶段不做 (C,1)->(T,C) 的广播推导, 直接报
"Tensor shape must be consistent or broadcast compatible"。

修复策略(保持融合语义, 简化到能编译):
  - 权重改成逐 tap 的 1D 形状 w[C,K] -> 逐次切片 w_k: (C,) , 再用 reshape 到 (1,C)
    后与 (T,C) 广播 —— PyPTO 对 (1,C)→(T,C) 广播是支持的。
  - 抽 x 的移位行也是一维 reshape 显式化: 直接在 kernel 内部对 xp 做静态切片
    xp[k:k+T, :] -> (T,C) 已是合法 2D 视图。
  - cast 使用 pypto.cast(x, DT_BF16)。
  - residual 加法在 bf16 域进行。
  - 通道 tile 拆小(CT=1280, 8 行/tile)保证 UB 预算 < 180KB。
  - 去掉未使用的 x 输入(只保留 xp), 避免重复绑定同一块显存造成的 pass-through 冲突。
"""

import torch
import torch_npu
import pypto

import cap_bench_lib

T, C, K = 192, 5120, 4
CT = 1280


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def shortconv_cast_residual(
        xp: pypto.Tensor((T + K - 1, C), pypto.DT_FP32),
        w:  pypto.Tensor((K, C), pypto.DT_FP32),
        r:  pypto.Tensor((T, C), pypto.DT_BF16),
        o:  pypto.Tensor((T, C), pypto.DT_BF16)):
    pypto.set_vec_tile_shapes(8, CT)

    # tap 0: 主初始化, x_0 形状 (T,C), w_0 形状 (1,C) -> 广播
    w0 = pypto.reshape(w[0:1, :], (1, C))
    acc = pypto.mul(xp[0:T, :], w0)

    for k in range(1, K):
        wk = pypto.reshape(w[k:k + 1, :], (1, C))
        xk = xp[k:k + T, :]
        acc = pypto.add(acc, pypto.mul(xk, wk))

    accb = pypto.cast(acc, pypto.DT_BF16)
    o[:] = pypto.add(accb, r)


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)

    # x_raw 带前置 K-1 行 zero padding 语义: 这里用随机数即可, 只要 cann_fn 和
    # check_fn 使用同一份数据即可等价。
    x_raw = torch.randn(T + K - 1, C, dtype=torch.float32).npu()
    w = torch.randn(K, C, dtype=torch.float32).npu()
    r = torch.randn(T, C, dtype=torch.bfloat16).npu()

    o_pto = torch.zeros(T, C, dtype=torch.bfloat16).npu()
    o_ref = torch.zeros(T, C, dtype=torch.bfloat16).npu()

    def _ref_compute():
        acc = x_raw[0:T, :] * w[0:1, :]
        for k in range(1, K):
            acc = acc + x_raw[k:k + T, :] * w[k:k + 1, :]
        return acc.to(torch.bfloat16) + r

    def pto_fn():
        shortconv_cast_residual(x_raw, w, r, o_pto)

    def cann_fn():
        # CANN 各段之和: K 次 mul + (K-1) 次 add + cast + 残差 add
        o_ref.copy_(_ref_compute())

    def check_fn():
        pto_fn()
        ref = _ref_compute()
        torch.npu.synchronize()
        return (o_pto.float() - ref.float()).abs().max().item()

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=0.05)
