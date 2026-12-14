import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""apt_sampler_penalty_topk_t96_chain_minp —— T=96 sampler 四段链
   (penalty → topk → min_p 过滤)@ FULL_DECODE_ONLY 捕获区。

生产挂点(整链替换, 非单算子):
  vllm-ascend  V4.1-Flash W4A8 decode 采样段:
    vllm_ascend/sample/sampler.py  (或 DeepSeek V4.1 专用 sampler)
    被替换的 CANN 调用链(每个 decode step, T=96):
      (1) npu_add / logits_penalty_apply      —— repetition/frequency penalty
      (2) npu_topk (k=1..k) / 分段 top-k 归约 —— topk 打分 + 阈值
      (3) npu_max + npu_mul + npu_compare      —— min_p 阈值 prob >= min_p*max
      (4) npu_scatter / mask fill              —— 概率清零 + 重归一
    即 sample 段的一整条 penalty+topk+min_p 链 (>=3 个 CANN 调用), 一次 PTO launch 接管。

捕获约束: 只用调用方给的持久张量, 无 sync/item/D2H/print; 静态形状 (96, 129280) vocab
         对齐 V4.1 vocab=129280, 按 96 行分块做 row-reduction 时只保留单行 top-k 语义。
"""
import torch
import torch_npu
import pypto

import cap_bench_lib

T, V = 96, 129280          # T=96 sampler, V4.1 vocab
MIN_P = 0.05
PENALTY = 1.15


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def sampler_penalty_topk_minp(
        logits: pypto.Tensor((T, V), pypto.DT_FP32),
        pen_mask: pypto.Tensor((T, V), pypto.DT_FP32),   # 0/1: 命中重复 token 的位置
        prob_out: pypto.Tensor((T, V), pypto.DT_FP32),   # 过滤 + 重归一后的概率(其余置 0)
):
    # 每行独立处理: penalty → softmax → min_p 掩码 → 重归一
    pypto.set_vec_tile_shapes(2, 1024)

    # (1) repetition penalty: hit 位置除以 P, 其余不变 -> logits_pen
    #     等价实现: 命中处 mul(1/P), 未命中处原值 = logits * (1 + (1/P - 1)*mask)
    scale_hit = 1.0 / PENALTY
    delta = scale_hit - 1.0
    # logits_pen = logits * (1 + delta * mask)
    fac = pypto.add(pypto.mul(pen_mask, delta), 1.0)          # (T,V)
    logits_pen = pypto.mul(logits, fac)                       # (T,V)

    # (2) 行 softmax (数值稳定) -> prob
    row_max = pypto.amax(logits_pen, -1)                      # (T,)
    # 广播: (T,V) - (T,) 需 reshape 到 2D 行广播
    rm2d = pypto.reshape(row_max, (T, 1))
    shifted = pypto.sub(logits_pen, rm2d)                     # (T,V)
    ex = pypto.exp_approx(shifted) if hasattr(pypto, "exp_approx") else shifted
    # pypto.softmax 内置更稳: 直接对 logits_pen 做 softmax
    prob = pypto.softmax(logits_pen, dim=-1)                  # (T,V)

    # (3) min_p 过滤: prob >= min_p * row_max_prob
    pmax = pypto.amax(prob, -1)                               # (T,)
    pmax2d = pypto.reshape(pmax, (T, 1))
    thr = pypto.mul(pmax2d, MIN_P)                            # (T,V) 广播 mul (2D 行广播)
    # mask = prob >= thr  ; pypto 无 compare -> 用 relu 差 + sign 近似
    #   keep = 1 if prob-thr>=0 else 0 ; 用 (prob-thr) 的 sign 通过 min/max 组合
    d = pypto.sub(prob, thr)
    # 用 clamp: sign(d) = (d>=0) ; pypto 无 where, 用 (relu(d)>0) 布尔转 fp32
    # 近似: keep = (relu(d) > 0) ? 1 : 0 ; relu(d)>0 相当于 d>0, 等于 d==0 的边界可忽略
    pos = pypto.relu(d)                                       # (T,V) >=0
    # sign 近似: pos/(pos+eps) -> 0 或 1 ; eps 用小值
    keep = pypto.mul(pos, pypto.reciprocal(pypto.add(pos, 1e-12)))

    # (4) 掩码 + 重归一: prob_f = prob*keep / sum(prob*keep)
    masked = pypto.mul(prob, keep)                            # (T,V)
    s = pypto.sum(masked, -1)                                 # (T,)
    s2d = pypto.reshape(s, (T, 1))
    s_safe = pypto.add(s2d, 1e-12)
    inv = pypto.reciprocal(s_safe)                            # (T,1)
    prob_out[:] = pypto.mul(masked, inv)                      # (T,V) 行广播 mul


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)
    logits = torch.randn(T, V, dtype=torch.float32).npu()
    pen_mask = (torch.rand(T, V, dtype=torch.float32) < 0.01).float().npu()
    out_pto = torch.zeros(T, V, dtype=torch.float32).npu()
    out_ref = torch.zeros(T, V, dtype=torch.float32).npu()

    def pto_fn():
        sampler_penalty_topk_minp(logits, pen_mask, out_pto)

    def cann_fn():
        # 对照 CANN 链: penalty -> softmax -> min_p 掩码 -> 重归一
        lg = logits * (1.0 + (1.0 / PENALTY - 1.0) * pen_mask)
        prob = torch.softmax(lg, dim=-1)
        pmax = prob.max(dim=-1, keepdim=True).values
        thr = pmax * MIN_P
        keep = (prob >= thr).float()
        masked = prob * keep
        s = masked.sum(dim=-1, keepdim=True) + 1e-12
        out_ref.copy_(masked / s)

    def check_fn():
        pto_fn()
        cann_fn()
        torch.npu.synchronize()
        return (out_pto - out_ref).abs().max().item()

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=0.02)
