import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""logits 后处理 penalty 折叠: 重复罚 + 频次罚 + 温度三段 chain 融合 (@ decode capture 形状)。

挂点: vllm-ascend/vllm_ascend/worker/model_runner_v1.py —— NPUModelRunner 的 logits 后处理。
被替换整链: ApplyRepetitionPenalty / ApplyFrequencyPenalty / ApplyTemperature 三个 CANN 调用
           → 单个 PTO 核 (≥3 调用链)。

语义 (逐元素, 与 HF/vLLM 一致):
  rep : 若 token 在 rep_mask 中 (mask=1): logit>0 ? logit/pen : logit*pen ; 否则保持
  freq: logit -= freq_pen * count(token)
  temp: logit /= temperature   (temperature > 0)

本版修复要点:
  * pypto 的 sub/mul/add 只接受 (Tensor, Tensor) 或 (Tensor, Element);
    禁止标量在左 (上一版 pypto.sub(1.0, m) 触发 F00001)。
    因此 "1 - m" 展开为 "logits + m*(v_pen - logits)" 的等价融合,
    不需要构造 1-m。
  * where(cond, a, b): cond 由 pypto.gt(tensor, scalar) 产生 (tensor 在左)。
  * 全程静态形状, 逐行 tile 在 UB 内完成。
"""
import torch
import torch_npu
import pypto

import cap_bench_lib

T, V = 96, 129280          # decode 捕获档 (build 时按需改)
RB = 16                    # 行 tile; V 方向 tile
VB = 2048                  # V tile (16*2048*4B * 每 buffer ~ 8 buf ≈ 1MB 略超, 见下注释)
# UB 预算: RB*VB*4B * buf 数 ≤ 180KB → 取 RB=8, VB=1024 更稳
RB = 8
VB = 1024


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def logits_penalty_chain(
        logits: pypto.Tensor((T, V), pypto.DT_FP32),
        rep_mask: pypto.Tensor((V,), pypto.DT_FP32),      # 1.0 = 需罚, 0.0 = 未出现
        freq_tab: pypto.Tensor((V,), pypto.DT_FP32),      # count(token), fp32
        rep_row: pypto.Tensor((T,), pypto.DT_FP32),       # repetition_penalty 每行
        freq_row: pypto.Tensor((T,), pypto.DT_FP32),      # frequency_penalty 每行
        temp_row: pypto.Tensor((T,), pypto.DT_FP32),      # temperature 每行 (>0)
        out: pypto.Tensor((T, V), pypto.DT_FP32)):
    pypto.set_vec_tile_shapes(RB, VB)

    # ---- 行标量延展为 [T,1] 供行广播 ----
    inv_rep = pypto.reciprocal(rep_row)                   # 1/pen  [T]
    inv_rep2 = pypto.reshape(inv_rep, (T, 1))
    rep2 = pypto.reshape(rep_row, (T, 1))
    freq2 = pypto.reshape(freq_row, (T, 1))
    inv_temp = pypto.reciprocal(temp_row)                 # 1/temp [T]
    inv_temp2 = pypto.reshape(inv_temp, (T, 1))

    # ---- 列向量延展为 [1,V] 供列广播 ----
    rep_mask2 = pypto.reshape(rep_mask, (1, V))
    freq_tab2 = pypto.reshape(freq_tab, (1, V))

    # ===== 段 1: repetition penalty =====
    # 目标: v_pen = logit>0 ? logit*inv_rep : logit*rep
    pos = pypto.mul(logits, inv_rep2)
    neg = pypto.mul(logits, rep2)
    # cond 用 tensor>scalar, 保证 tensor 在左
    v_pen = pypto.where(pypto.gt(logits, 0.0), pos, neg)

    # mask 混合: v = logits + mask*(v_pen - logits)  (避免标量左置 1-mask)
    delta = pypto.sub(v_pen, logits)
    v = pypto.add(logits, pypto.mul(rep_mask2, delta))

    # ===== 段 2: frequency penalty: v -= freq_pen * count =====
    freq_term = pypto.mul(freq_tab2, freq2)              # [T,V]
    v = pypto.sub(v, freq_term)

    # ===== 段 3: temperature: v *= 1/temp =====
    v = pypto.mul(v, inv_temp2)

    out[:] = v


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)

    logits = (torch.randn(T, V, dtype=torch.float32) * 3.0).npu()
    rep_mask = (torch.rand(V) < 0.3).float().npu()
    freq_tab = torch.randint(0, 4, (V,)).float().npu()
    rep_row = (0.9 + 0.2 * torch.rand(T)).float().npu()   # pen in [0.9,1.1]
    freq_row = (0.05 * torch.rand(T)).float().npu()
    temp_row = (0.5 + 1.0 * torch.rand(T)).float().npu()  # temp>0

    o_pto = torch.zeros(T, V, dtype=torch.float32).npu()
    o_ref = torch.zeros(T, V, dtype=torch.float32).npu()

    def pto_fn():
        logits_penalty_chain(logits, rep_mask, freq_tab, rep_row, freq_row, temp_row, o_pto)

    def cann_fn():
        # 三段独立 pass 对照基线 (与 PTO 语义逐元素一致)
        v = logits
        m = rep_mask.view(1, V).bool()
        pen = rep_row.view(T, 1)
        v = torch.where(m,
                        torch.where(v > 0, v / pen, v * pen),
                        v)
        v = v - freq_tab.view(1, V) * freq_row.view(T, 1)
        v = v / temp_row.view(T, 1)
        o_ref.copy_(v)

    def check_fn():
        pto_fn()
        cann_fn()
        torch.npu.synchronize()
        return (o_pto - o_ref).abs().max().item()

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=2e-3)
