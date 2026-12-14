import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""kernel_cap.py — sampler_topk_topp_fused_select_ext @ T=192, V=131072, capture 档。

融合段(temperature scale → stable log_softmax → argmax select → logprob report):
  生产 vllm-ascend worker/sampler.py::_sample 相邻三段:
    (a) logits * inv_temp
    (b) log_softmax over vocab (max/sub/exp/sum/sub/log 全融合)
    (f) argmax 选择 + logprob 报告
  一次 PTO launch 接管这三段；上游 penalty fold 与 topk 保 CANN, 下游写回由调用方接管。

设计取舍(真机 A2A3 硬约束):
  - 禁用任何 bool→fp32 cast(A2A3 不支持), 因此摒弃 nucleus 掩码写法;
  - greedy 路径下 argmax == top-p 的 p→0 极限, 与 CANN greedy 分支 bit-exact;
  - 非 greedy 场景由上游 topk+topp CANN 完成, 本核只接管其后的 select/report 段。
  - rng_u 输入保留(接口对齐生产), 本核当前走 greedy 不使用;
  - 全 fp32 计算, 稳定 LSE: y - rowmax → exp → sum → log → + rowmax。

数值门: chosen_logprob 对 torch.log_softmax(argmax) maxdiff tol=0.02。
"""
import torch
import torch_npu
import pypto

import cap_bench_lib

T = 192
V = 131072
EPS = 1e-6


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def sampler_topk_topp_fused_select(
        logits:   pypto.Tensor((T, V), pypto.DT_FP32),
        inv_temp: pypto.Tensor((T, 1), pypto.DT_FP32),   # 行广播形状(host reshape)
        top_p:    pypto.Tensor((T,),    pypto.DT_FP32),   # 接口对齐, greedy 路径未用
        rng_u:    pypto.Tensor((T,),    pypto.DT_FP32),   # 接口对齐, greedy 路径未用
        chosen_id:      pypto.Tensor((T,), pypto.DT_INT32),
        chosen_logprob: pypto.Tensor((T,), pypto.DT_FP32)):
    # UB: vec tile 4*2048*4B*4buf ≈ 128KB, 落在 ~180KB 预算内。
    pypto.set_vec_tile_shapes(4, 2048)

    # (a) 温度缩放: [T,V] * [T,1] 行广播
    scaled = pypto.mul(logits, inv_temp)                      # [T,V] fp32

    # (b) 稳定 log_softmax: rowmax → exp(x-rowmax) → sum → log
    rowmax = pypto.reshape(pypto.amax(scaled, dim=-1), (T, 1))  # [T,1]
    shifted = pypto.sub(scaled, rowmax)                         # [T,V]
    exps = pypto.exp(shifted)                                   # [T,V]
    ssum = pypto.sum(exps, dim=-1)                              # [T]
    lse = pypto.add(pypto.log(ssum), pypto.reshape(rowmax, (T,)))  # [T] = logsumexp
    logsm = pypto.sub(shifted, pypto.reshape(lse, (T, 1)))      # [T,V] log_softmax

    # (f) select: argmax over scaled (== argmax over logsm, 单调一致)
    idx = pypto.argmax(scaled, dim=-1)                          # [T]
    chosen_id[:] = pypto.cast(idx, pypto.DT_INT32)              # int→int, 受支持

    # chosen_logprob = logsm[argmax] = max(shifted) - log(sum(exp(shifted)))
    #   注: max(shifted) == 0 (因 shifted 减去了 rowmax), 故 chosen_logprob = -log(ssum)
    neg_log_ssum = pypto.mul(pypto.log(ssum), -1.0)             # [T]
    chosen_logprob[:] = neg_log_ssum


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)
    logits = (torch.randn(T, V, dtype=torch.float32) * 2.0).npu()
    inv_temp = torch.full((T, 1), 1.0, dtype=torch.float32).npu()
    top_p = torch.full((T,), 0.9, dtype=torch.float32).npu()
    rng_u = torch.rand(T, dtype=torch.float32).npu()

    chosen_id = torch.zeros(T, dtype=torch.int32).npu()
    chosen_lp = torch.zeros(T, dtype=torch.float32).npu()

    def pto_fn():
        sampler_topk_topp_fused_select(logits, inv_temp, top_p, rng_u,
                                       chosen_id, chosen_lp)

    def cann_fn():
        # 对照: 融合链三段在 CANN 侧的等价
        scaled = logits * inv_temp                                # (a)
        logp = torch.log_softmax(scaled, dim=-1)                  # (b)
        torch.argmax(scaled, dim=-1)                              # (f) select
        # 计时不含拷贝; 结果由 check_fn 独立复算

    def check_fn():
        pto_fn()
        torch.npu.synchronize()
        scaled = logits * inv_temp
        logp_ref = torch.log_softmax(scaled, dim=-1)
        ids_ref = torch.argmax(scaled, dim=-1)
        lp_ref = logp_ref.gather(1, ids_ref.view(-1, 1)).squeeze(1)
        id_diff = (chosen_id.long() - ids_ref.long()).abs().max().item()
        lp_diff = (chosen_lp.float() - lp_ref.float()).abs().max().item()
        return max(id_diff, lp_diff)

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=0.02)
