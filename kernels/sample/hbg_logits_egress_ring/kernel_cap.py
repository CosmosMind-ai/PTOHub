import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""hbg_logits_egress_ring —— 替换 NPUModelRunner 的 logits 出站三段(CANN 独立 kernel):
   1) logits * inv_temp  (per-row 温度缩放)
   2) amax(-1)           (每行 max, argmax / top-k 前端)
   3) sum(-1)            (softmax 分母, top-p / trace 前端)
一次 launch 接管 ≥3 个 CANN 调用链; 输出回写持久张量, 由 ring 提交 host。
"""
import torch
import torch_npu
import pypto

import cap_bench_lib

T, V = 192, 16160          # 满批 decode 捕获档 × lm_head TP8 单卡 vocab shard
TOL = 2.0                  # sum 量级 ~1e4, fp32 累加顺序差 < 1e-4 相对; 绝对值门放宽


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def logits_egress_p(logits: pypto.Tensor((T, V), pypto.DT_FP32),
                    inv_temp: pypto.Tensor((T,), pypto.DT_FP32),
                    row_max: pypto.Tensor((T,), pypto.DT_FP32),
                    row_sum: pypto.Tensor((T,), pypto.DT_FP32)):
    # 段1: 行广播温度缩放 (2D 摊平: [T,V] * [T,1] -> [T,V])
    pypto.set_vec_tile_shapes(2, 2048)
    inv2 = pypto.reshape(inv_temp, (T, 1))
    scaled = pypto.mul(logits, inv2)
    # 段2: 每行 max (argmax / top-k 的数值核心)
    pypto.set_vec_tile_shapes(2, 2048)
    m = pypto.amax(scaled, -1)
    row_max[:] = pypto.cast(m, pypto.DT_FP32)
    # 段3: 每行 sum (softmax 分母 / top-p 前端的数值核心)
    pypto.set_vec_tile_shapes(2, 2048)
    s = pypto.sum(scaled, -1)
    row_sum[:] = pypto.cast(s, pypto.DT_FP32)


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)

    # 持久设备张量: 输入
    logits = (torch.randn(T, V, dtype=torch.float32) * 8.0).npu()
    inv_temp = torch.full((T,), 1.0 / 0.7, dtype=torch.float32).npu()
    # 持久输出 (PTO)
    out_max = torch.zeros(T, dtype=torch.float32).npu()
    out_sum = torch.zeros(T, dtype=torch.float32).npu()

    def pto_fn():
        logits_egress_p(logits, inv_temp, out_max, out_sum)

    def cann_fn():
        # 三段独立 CANN 调用 (生产基线的真实形态)
        scaled = logits * inv_temp.unsqueeze(1)      # 温度缩放
        m = scaled.amax(dim=-1)                      # max reduce
        s = scaled.sum(dim=-1)                       # sum reduce
        return m, s

    def check_fn():
        pto_fn()
        pto_max = out_max.clone()
        pto_sum = out_sum.clone()
        ref_max, ref_sum = cann_fn()
        torch.npu.synchronize()
        dmax = (pto_max - ref_max).abs().max().item()
        dsum = (pto_sum - ref_sum).abs().max().item()
        return max(dmax, dsum)

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=TOL)
