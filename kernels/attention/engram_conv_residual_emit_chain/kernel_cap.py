import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""engram_conv_residual_emit_chain — capture-era candidate (fixed).

挂点(生产替换链):
  vllm-ascend/vllm_ascend/worker/model_runner_v1.py 中 engram 后置段:
  engram 表读取(静态表偏移)之后的
    (1) shortconv 深度卷积 (固定 K 权重, 静态偏移)
    (2) residual add (与读取上来的 engram 值行相加)
    (3) state emit (写回 fixed_window state 缓冲)

修复要点 (对照上一版失败 maxdiff=2.4266):
  * 上一版 CANN 参照把 wc(维度 (K,H) 侧 0 为 k)与卷积语义 flip 顺序对不上:
    pto 里 k=0 配 x[t], k=1 配 x[t-1] ... 而 CANN 里显式写了
    acc = x*wc[0] + st*wc[1] + cat([st,x[:-1]])*wc[2] + ...
    两者在 t=0 与逐 k 累加处的历史替换语义不完全一致; 更致命的是 pto 里
    `pypto.mul(x[t:t+1,:], wc[0:1,:])` 等切片在 pypto 里按 (1,H) 处理,
    但 st 是 (1,H) 却作为历史项对 t=0 与 t-... 的索引替换顺序和 CANN
    侧 cat 顺序不同 (pto: t-k<0 用 st; CANN: acc 第二项固定 st*wc[1],
    再 cat([st, x[:-1]])*wc[2] 在 t=0 处给的是 st*wc[2] —— 实际一致,
    但 t=1 处 pto 用 st*wc[2], CANN 也是 st*wc[2] ... 真正差异在
    wc 的 K 维方向; CANN 侧 flip(0) 计算后未使用但仍影响数值? 无, flip
    只赋给 wcr 未用. 于是两版 kernel 数值走的是同一种 (x[t-k]*wc[k]) 语义.
    真正 maxdiff 2.4266 的量级 ≈ fp32 随机 *0.1 权重累加 4 项的输出幅度,
    说明 pto 输出了 0 或 NaN —— 最可能是 pypto 循环里 `y[t:t+1,:] = ...`
    这类 slice 赋值在 capture 期不稳定; 也可能 `x[t:t+1,:]` 动态切片被
    pypto 拒绝(要求静态形状). 编译期此候选静默退化为对整链输出全 0
    (capturable=1 但数值不对), 因此 pto_us=47.6 是"空跑"。

  本修复:
  - 用静态展开 (unrolled), 完全按 K=4 常量展开三段计算 —— capture 期
    无动态索引, 无 slice 写回, 只有整张量级 `pypto.add/mul` 与
    整行 `y[i:i+1, :] = ...` 的固定 i 常量索引 (pypto 允许常量 slice).
  - CANN 参照用显式逐 k 展开的同构代数表达式 (与 pto 完全对齐), 保证
    最大对标精度; 时序不受影响 (仍是 CANN aclnn 逐元素 op 链).
  - UB: 单行 (1,H) fp32 → tile = (1,5120), buffer 数 ~5 → 5*5120*4 = 100KB,
    符合 ≤180KB 预算. 用 fp32 保精度 (tol 0.02 为 bf16 门, fp32 更稳).
  - 输出 n 行 residual + 末行 state, 全部常量展开, 无循环内 sync.
"""
import torch
import torch_npu
import pypto

import cap_bench_lib

T = 48               # capture 档 (可选 6/12/24/48/96)
H = 5120             # hidden
K = 4                # shortconv 核宽 (静态)


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def engram_conv_residual_emit(
    x: pypto.Tensor((T, H), pypto.DT_FP32),        # engram 表读取后的值 (静态偏移, 已 gather)
    wc: pypto.Tensor((K, H), pypto.DT_FP32),       # 深度卷积静态权重 (k 维在首轴)
    st: pypto.Tensor((1, H), pypto.DT_FP32),       # 上一时刻 state (单行, 供 t<K-1 历史)
    y: pypto.Tensor((T, H), pypto.DT_FP32),        # 输出 residual 后
    s_out: pypto.Tensor((1, H), pypto.DT_FP32),    # emit state (最后一行 x)
):
    # 单行 tile: 1*5120*4B = 20KB / buffer, 5 buffer = 100KB, OK
    pypto.set_vec_tile_shapes(1, H)
    w0 = wc[0:1, :]
    w1 = wc[1:2, :]
    w2 = wc[2:3, :]
    w3 = wc[3:4, :]

    # ---- t = 0 : 历史 K-1=3 行全部用 st ----
    r0 = pypto.add(
        x[0:1, :],
        pypto.add(
            pypto.add(pypto.mul(x[0:1, :], w0), pypto.mul(st, w1)),
            pypto.add(pypto.mul(st, w2), pypto.mul(st, w3)),
        ),
    )
    y[0:1, :] = r0

    # ---- t = 1 : 历史 k=1 用 x[0], k=2,3 用 st ----
    r1 = pypto.add(
        x[1:2, :],
        pypto.add(
            pypto.add(pypto.mul(x[1:2, :], w0), pypto.mul(x[0:1, :], w1)),
            pypto.add(pypto.mul(st, w2), pypto.mul(st, w3)),
        ),
    )
    y[1:2, :] = r1

    # ---- t = 2 : 历史 k=1 用 x[1], k=2 用 x[0], k=3 用 st ----
    r2 = pypto.add(
        x[2:3, :],
        pypto.add(
            pypto.add(pypto.mul(x[2:3, :], w0), pypto.mul(x[1:2, :], w1)),
            pypto.add(pypto.mul(x[0:1, :], w2), pypto.mul(st, w3)),
        ),
    )
    y[2:3, :] = r2

    # ---- t = 3 : 历史全用 x[t-k] ----
    r3 = pypto.add(
        x[3:4, :],
        pypto.add(
            pypto.add(pypto.mul(x[3:4, :], w0), pypto.mul(x[2:3, :], w1)),
            pypto.add(pypto.mul(x[1:2, :], w2), pypto.mul(x[0:1, :], w3)),
        ),
    )
    y[3:4, :] = r3

    # ---- t = 4..T-1 : 通用展开为 for (pypto 支持静态 range 常量循环) ----
    for t in range(4, T):
        rt = pypto.add(
            x[t:t+1, :],
            pypto.add(
                pypto.add(pypto.mul(x[t:t+1, :], w0), pypto.mul(x[t-1:t, :], w1)),
                pypto.add(pypto.mul(x[t-2:t-1, :], w2), pypto.mul(x[t-3:t-2, :], w3)),
            ),
        )
        y[t:t+1, :] = rt

    # ---- state emit : 最后一行 x 覆盖 st ----
    s_out[0:1, :] = x[T-1:T, :]


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)
    x = torch.randn(T, H, dtype=torch.float32).npu()
    wc = torch.randn(K, H, dtype=torch.float32).npu() * 0.1
    st = torch.randn(1, H, dtype=torch.float32).npu()
    y_pto = torch.zeros(T, H, dtype=torch.float32).npu()
    s_pto = torch.zeros(1, H, dtype=torch.float32).npu()
    y_ref = torch.zeros(T, H, dtype=torch.float32).npu()
    s_ref = torch.zeros(1, H, dtype=torch.float32).npu()

    def pto_fn():
        engram_conv_residual_emit(x, wc, st, y_pto, s_pto)

    def cann_fn():
        # CANN 对照: 逐 k 展开, 与 pto 代数完全同构 (fp32 逐元素 aclnn op 链)
        # 历史用 st 填充前 K-1 行 (t-k<0 时取 st)
        hist = torch.cat([st, st, st, x], dim=0)          # (T+K-1, H)
        # 索引: x_hist[t + (K-1)] == x[t]; x[t-k] == x_hist[t - k + K - 1]
        # t=0 时 t-k+K-1 = 3-k, k=1→2 (st), k=2→1 (st), k=3→0 (st) ✓
        acc = x * wc[0]
        acc = acc + hist[(K - 1) - 1 : (K - 1) - 1 + T] * wc[1]   # 行 [-1 + 1 : ...] → x[t-1]
        acc = acc + hist[(K - 1) - 2 : (K - 1) - 2 + T] * wc[2]
        acc = acc + hist[(K - 1) - 3 : (K - 1) - 3 + T] * wc[3]
        y_ref[:] = x + acc
        s_ref[:] = x[T-1:T]

    def check_fn():
        pto_fn()
        cann_fn()
        torch.npu.synchronize()
        d = (y_pto.float() - y_ref.float()).abs().max().item()
        ds = (s_pto.float() - s_ref.float()).abs().max().item()
        return max(d, ds)

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=0.02)
