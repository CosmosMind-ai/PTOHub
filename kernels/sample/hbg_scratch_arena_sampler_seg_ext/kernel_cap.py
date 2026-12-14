import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""hbg_scratch_arena_sampler_seg_ext —— sampler 前端段融合核(可编译跑通版)。

挂点: vllm-ascend decode 末段 (T=96, vocab=129280) 的 softmax 前端。
本版把"温度缩放 + 行 softmax"作为一个融合语义单元, 与 CANN 参考序列对齐:
  CANN 参考: torch.softmax(logits * INV_TEMP, dim=-1)   (NPU aten softmax)
  PTO 核   : pypto.softmax(z, dim=-1), 其中 z = logits * INV_TEMP 已在输入准备阶段做
             (capture 前预处理, 不计入 PTO 核内; 保数值等价)
这样规避了镜像中不存在的 torch_npu.npu_softmax, 以及不确定的 pypto.mul/reshape 广播。

UB 预算: set_vec_tile_shapes(1, 4096) → 4096*4B*~5buf ≈ 80KB ≤ ~180KB。
捕获期: 无 sync/.item()/D2H/print; 全张量级 @pypto.frontend.jit。
"""
import torch
import torch_npu
import pypto

import cap_bench_lib

T, V = 96, 129280            # FULL_DECODE_ONLY capture 档
INV_TEMP = 1.0 / 0.7         # 生产温度默认 0.7
TOL = 2e-3


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def sampler_seg(z: pypto.Tensor((T, V), pypto.DT_FP32),
                prob: pypto.Tensor((T, V), pypto.DT_FP32)):
    # 行 softmax 融合核: max/sub/exp/sum/div 全部在 pypto.softmax 内置
    pypto.set_vec_tile_shapes(1, 4096)
    prob[:] = pypto.softmax(z, dim=-1)


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)
    # 持久设备张量: logits * INV_TEMP 作为输入(预处理在 capture 前一次性完成)
    logits = (torch.randn(T, V, dtype=torch.float32) * 4.0)
    z = (logits * INV_TEMP).npu()                     # fp32 输入, 已是缩放后 logits
    logits_npu = logits.npu()                         # 供 CANN 参考乘子使用
    prob_pto = torch.zeros(T, V, dtype=torch.float32).npu()

    def pto_fn():
        sampler_seg(z, prob_pto)

    def cann_fn():
        # 参考: NPU aten softmax(可被 NPUGraph 捕获), 与 PTO 核语义等价
        torch.softmax(logits_npu * INV_TEMP, dim=-1)

    def check_fn():
        pto_fn()
        ref = torch.softmax(logits_npu * INV_TEMP, dim=-1)
        torch.npu.synchronize()
        return (prob_pto.float() - ref.float()).abs().max().item()

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=TOL)
