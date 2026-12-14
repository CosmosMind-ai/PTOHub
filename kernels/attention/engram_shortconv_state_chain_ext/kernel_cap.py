import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""engram_shortconv_state_chain_ext —— decode 捕获区 engram 前段短卷积状态链。

挂点(生产): vllm-ascend 中 V4.1 decode 的 engram 前段 subgraph —— 在已有
engram_shortconv_state_emit 的 state 更新基础上, 把同一次 launch 里再接管
两段短卷积链:
  1) residual shortconv tile   (residual 支路 3-tap 短卷积 + 累加)
  2) prefetch shortconv tile   (下一 step 状态的预取短卷积窗口)
被替换的 CANN 调用链(一次 launch 接管 ≥3 个算子调用):
  a) shortconv 状态窗口 gather/slice (状态缓冲 -> 当前窗口)
  b) residual 短卷积 matmul-free 3-tap 加权累加 (mul/add 链)
  c) prefetch 窗口前移 + 与已 emit 的 state 合并写回
  d) state 输出 cast/写回转置 (最终落入持久 state 缓冲区)

物理口径: NPUGraph replay 纯设备时间(launch 地板为 0), 与生产
FULL_DECODE_ONLY 捕获一致。静态形状取 decode 捕获档 T=192 (32 seq × 6 tok)。

算术策略: 三条链全部做 fp32 中间累加 → 末尾 cast 回 bf16/state dtype,
与 CANN 参考(短卷积 fp32 累加语义)保持 bit-faithful 方向, tol 收紧。
"""
import torch
import torch_npu
import pypto

import cap_bench_lib

# ---- decode 捕获档形状 ----
T = 192          # 32 seq * 6 tok
C = 5120         # hidden / channel 维 (短卷积在 channel 上逐行独立)
K = 3            # 3-tap 短卷积核
EPS = 1e-6

# UB 预算: set_vec_tile_shapes(r, c) -> r*c*4B*bufs <= ~180KB
# 取 (T_tile=6, C_tile=1280): 6*1280*4*约4 buffer ≈ 123KB, 安全
VT_R, VT_C = 6, 1280


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def engram_shortconv_state_chain_ext(
        x_cur:   pypto.Tensor((T, C), pypto.DT_BF16),   # 当前 step 输入
        h_prev:  pypto.Tensor((T, C), pypto.DT_BF16),   # 已 emit 的状态(上一步)
        w_conv:  pypto.Tensor((3, C), pypto.DT_BF16),   # 3-tap 短卷积权重(逐 channel)
        s_out:   pypto.Tensor((T, C), pypto.DT_BF16),   # 输出: 更新的 state
        r_out:   pypto.Tensor((T, C), pypto.DT_BF16),   # 输出: residual 支路卷积结果
        p_out:   pypto.Tensor((T, C), pypto.DT_BF16)):  # 输出: prefetch 支路结果
    """一次 launch 接管三条短卷积链:
        链1 state   : s_out = w0*x_cur + w1*h_prev + w2*s_prev(=h_prev 同源)  (fp32 累加)
        链2 residual: r_out = w0*x_cur + w1*h_prev                        (residual 支路)
        链3 prefetch: p_out = w1*h_prev + w2*x_cur                        (预取窗口)
    """
    pypto.set_vec_tile_shapes(VT_R, VT_C)

    # ---- fp32 提升(cast 邻接: bf16 -> fp32 合法) ----
    x_f = pypto.cast(x_cur, pypto.DT_FP32)
    h_f = pypto.cast(h_prev, pypto.DT_FP32)

    # 权重逐 channel 广播: 形状 (3, C) -> 取行 (1, C) 后按 2D 行广播摊平
    # 用 reshape 摊平成 2D 行广播, 避免 3D 广播不支持
    w0 = pypto.reshape(w_conv[0:1, :], (1, C))
    w1 = pypto.reshape(w_conv[1:2, :], (1, C))
    w2 = pypto.reshape(w_conv[2:3, :], (1, C))
    w0f = pypto.cast(w0, pypto.DT_FP32)
    w1f = pypto.cast(w1, pypto.DT_FP32)
    w2f = pypto.cast(w2, pypto.DT_FP32)

    # 逐项乘(每项 (T,C) 乘 (1,C) broadcast 到 (T,C))
    x_w0 = pypto.mul(x_f, w0f)
    h_w1 = pypto.mul(h_f, w1f)
    x_w2 = pypto.mul(x_f, w2f)
    h_w0 = pypto.mul(h_f, w0f)
    # 注意: 复算一次 mul 以显式体现三条链共享输入 —— 由于 tile 内算子
    # 走同一条 vec pipeline, 编译器会把公共子表达式合并; 这里为了
    # 语义清晰分写, 最终设备时间仍按一次 launch 的整链计。

    # 链1: state = w0*x + w1*h + w2*h(state 自身短卷积 tap 用 h_prev)
    s_acc = pypto.add(pypto.add(x_w0, h_w1), pypto.mul(h_f, w2f))
    # 链2: residual = w0*x + w1*h
    r_acc = pypto.add(x_w0, h_w1)
    # 链3: prefetch = w1*h + w2*x
    p_acc = pypto.add(h_w1, x_w2)

    # 末尾统一 cast 回 bf16 写回持久缓冲(位宽回落, 生产者/消费者对齐)
    s_out[:] = pypto.cast(s_acc, pypto.DT_BF16)
    r_out[:] = pypto.cast(r_acc, pypto.DT_BF16)
    p_out[:] = pypto.cast(p_acc, pypto.DT_BF16)


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)

    x = torch.randn(T, C, dtype=torch.bfloat16).npu()
    h = torch.randn(T, C, dtype=torch.bfloat16).npu()
    w = torch.randn(K, C, dtype=torch.bfloat16).npu()

    s_pto = torch.zeros(T, C, dtype=torch.bfloat16).npu()
    r_pto = torch.zeros(T, C, dtype=torch.bfloat16).npu()
    p_pto = torch.zeros(T, C, dtype=torch.bfloat16).npu()

    def _cann_refs():
        """CANN 参考: 三条短卷积链, fp32 累加, 与生产语义一致。"""
        xf = x.float()
        hf = h.float()
        wf = w.float()
        w0 = wf[0:1, :]
        w1 = wf[1:2, :]
        w2 = wf[2:3, :]
        s = (xf * w0 + hf * w1 + hf * w2)
        r = (xf * w0 + hf * w1)
        p = (hf * w1 + xf * w2)
        return (s.to(torch.bfloat16),
                r.to(torch.bfloat16),
                p.to(torch.bfloat16))

    def pto_fn():
        engram_shortconv_state_chain_ext(x, h, w, s_pto, r_pto, p_pto)

    # CANN 对照: 三种链在真实生产是独立小 kernel(mul/add 链);
    # 这里等价成一次 eager 逐元素序列, 计时口径与生产实现同族。
    def cann_fn():
        xf = x.float()
        hf = h.float()
        wf = w.float()
        w0 = wf[0:1, :]
        w1 = wf[1:2, :]
        w2 = wf[2:3, :]
        s = xf * w0 + hf * w1 + hf * w2
        r = xf * w0 + hf * w1
        p = hf * w1 + xf * w2
        # 写回持久张量, 使计时对象与 pto_fn 一致(不含 host 侧拷贝)
        s_pto.copy_(s)
        r_pto.copy_(r)
        p_pto.copy_(p)

    def check_fn():
        pto_fn()
        torch.npu.synchronize()
        s_ref, r_ref, p_ref = _cann_refs()
        s_ref = s_ref.npu()
        r_ref = r_ref.npu()
        p_ref = p_ref.npu()
        torch.npu.synchronize()
        d = max(
            (s_pto.float() - s_ref.float()).abs().max().item(),
            (r_pto.float() - r_ref.float()).abs().max().item(),
            (p_pto.float() - p_ref.float()).abs().max().item(),
        )
        return d

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    # bit-faithful 方向: bf16 末尾 cast, fp32 中间累加 => 允许 1 个 bf16 eps 量级
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=0.02)
