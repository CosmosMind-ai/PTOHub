import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""kernel_cap.py — expert_scale_weight_fold，FULL_DECODE_ONLY，固定 192 档。

目标挂点：V4.1-Flash 模型 forward 的 routed-MoE 输出与残差相加处；
从 vllm_ascend/ops/fused_moe/ 的 combine 路径向该调用点核对张量生产者。
仅替换已按 token、slot 对齐后的 cast→mul→reduce_sum→residual_add→cast。
若生产路径已在 unpermute/collective 内加权，或加残差前还有跨卡归约，
则此挂点不成立；不得拆开融合算子或额外重排来构造输入。

专家输出和残差为 BF16，最终路由权重为 FP32。20 us 是整段 replay
入选线，不是测量结果；需同时满足数值门、可捕获且快于 CANN。
"""
import torch
import torch_npu
import pypto

import cap_bench_lib


TOKENS = 192
SLOTS = 6
HIDDEN = 5120
PACKED = SLOTS * HIDDEN


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def expert_scale_weight_fold(
    experts: pypto.Tensor((TOKENS, SLOTS, HIDDEN), pypto.DT_BF16),
    weights: pypto.Tensor((TOKENS, SLOTS), pypto.DT_FP32),
    residual: pypto.Tensor((TOKENS, HIDDEN), pypto.DT_BF16),
    output: pypto.Tensor((TOKENS, HIDDEN), pypto.DT_BF16),
):
    pypto.set_vec_tile_shapes(2, 1280)
    rows = pypto.reshape(experts, [TOKENS, PACKED])
    accum = pypto.mul(pypto.cast(rows[:, 0:5120], pypto.DT_FP32), weights[:, 0:1])
    accum = pypto.add(accum, pypto.mul(
        pypto.cast(rows[:, 5120:10240], pypto.DT_FP32), weights[:, 1:2]))
    accum = pypto.add(accum, pypto.mul(
        pypto.cast(rows[:, 10240:15360], pypto.DT_FP32), weights[:, 2:3]))
    accum = pypto.add(accum, pypto.mul(
        pypto.cast(rows[:, 15360:20480], pypto.DT_FP32), weights[:, 3:4]))
    accum = pypto.add(accum, pypto.mul(
        pypto.cast(rows[:, 20480:25600], pypto.DT_FP32), weights[:, 4:5]))
    accum = pypto.add(accum, pypto.mul(
        pypto.cast(rows[:, 25600:30720], pypto.DT_FP32), weights[:, 5:6]))
    merged = pypto.add(accum, pypto.cast(residual, pypto.DT_FP32))
    output[:] = pypto.cast(merged, pypto.DT_BF16)


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)
    experts = torch.randn(TOKENS, SLOTS, HIDDEN, dtype=torch.bfloat16).npu()
    weights = torch.randn(TOKENS, SLOTS, dtype=torch.float32).softmax(dim=1).npu()
    residual = torch.randn(TOKENS, HIDDEN, dtype=torch.bfloat16).npu()
    pto_output = torch.full_like(residual, float("nan"))
    cann_output = torch.empty_like(residual)

    weight_column = weights.unsqueeze(-1)
    experts_fp32 = torch.empty_like(experts, dtype=torch.float32)
    weighted = torch.empty_like(experts_fp32)
    summed = torch.empty_like(residual, dtype=torch.float32)

    def pto_fn():
        expert_scale_weight_fold(experts, weights, residual, pto_output)

    def cann_fn():
        experts_fp32.copy_(experts)
        torch.mul(experts_fp32, weight_column, out=weighted)
        torch.sum(weighted, dim=1, out=summed)
        summed.add_(residual)
        cann_output.copy_(summed)

    def check_fn():
        pto_fn()
        cann_fn()
        maxdiff = (pto_output.float() - cann_output.float()).abs().amax()
        return maxdiff.item()

    return pto_fn, cann_fn, check_fn


def main():
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=0.03125)


if __name__ == "__main__":
    main()
