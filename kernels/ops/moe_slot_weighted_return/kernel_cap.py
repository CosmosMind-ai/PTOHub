import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""moe_slot_weighted_return: V4.1-Flash FULL_DECODE_ONLY 捕获候选。

默认测 T=192；用 --tokens 24 或 --tokens 96 测其他静态档位。
输入为 token-major 连续布局，不包含 dispatch、重排或 shared expert 合并。
PTO 与 CANN 都执行 FP32 乘法、归约和残差加法，仅在写回时转 BF16。

T=192 的 35 us 筛选线按 CAP_BENCH 的 replay 设备时间判读。
胜出仍要求 capturable=1 且 pto_us < cann_us；未预设融合或实测收益。
"""

import argparse
import math

import torch
import torch_npu
import pypto

import cap_bench_lib


HIDDEN = 5120
SLOTS = 6
TOL = 0.0078125


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def weighted_return_24(
    experts: pypto.Tensor((24, 6, 5120), pypto.DT_BF16),
    weights: pypto.Tensor((24, 6), pypto.DT_FP32),
    residual: pypto.Tensor((24, 5120), pypto.DT_BF16),
    output: pypto.Tensor((24, 5120), pypto.DT_BF16),
):
    pypto.set_vec_tile_shapes(6, 640)
    expert_rows = pypto.cast(pypto.reshape(experts, [144, 5120]), pypto.DT_FP32)
    weight_rows = pypto.reshape(weights, [144, 1])
    weighted_rows = pypto.mul(expert_rows, weight_rows)
    pypto.set_vec_tile_shapes(1, 6, 640)
    weighted_slots = pypto.reshape(weighted_rows, [24, 6, 5120])
    slot_sum = pypto.sum(weighted_slots, 1, True)
    pypto.set_vec_tile_shapes(1, 640)
    routed = pypto.reshape(slot_sum, [24, 5120])
    output[:] = pypto.cast(
        pypto.add(routed, pypto.cast(residual, pypto.DT_FP32)), pypto.DT_BF16
    )


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def weighted_return_96(
    experts: pypto.Tensor((96, 6, 5120), pypto.DT_BF16),
    weights: pypto.Tensor((96, 6), pypto.DT_FP32),
    residual: pypto.Tensor((96, 5120), pypto.DT_BF16),
    output: pypto.Tensor((96, 5120), pypto.DT_BF16),
):
    pypto.set_vec_tile_shapes(6, 640)
    expert_rows = pypto.cast(pypto.reshape(experts, [576, 5120]), pypto.DT_FP32)
    weight_rows = pypto.reshape(weights, [576, 1])
    weighted_rows = pypto.mul(expert_rows, weight_rows)
    pypto.set_vec_tile_shapes(1, 6, 640)
    weighted_slots = pypto.reshape(weighted_rows, [96, 6, 5120])
    slot_sum = pypto.sum(weighted_slots, 1, True)
    pypto.set_vec_tile_shapes(1, 640)
    routed = pypto.reshape(slot_sum, [96, 5120])
    output[:] = pypto.cast(
        pypto.add(routed, pypto.cast(residual, pypto.DT_FP32)), pypto.DT_BF16
    )


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def weighted_return_192(
    experts: pypto.Tensor((192, 6, 5120), pypto.DT_BF16),
    weights: pypto.Tensor((192, 6), pypto.DT_FP32),
    residual: pypto.Tensor((192, 5120), pypto.DT_BF16),
    output: pypto.Tensor((192, 5120), pypto.DT_BF16),
):
    pypto.set_vec_tile_shapes(6, 640)
    expert_rows = pypto.cast(pypto.reshape(experts, [1152, 5120]), pypto.DT_FP32)
    weight_rows = pypto.reshape(weights, [1152, 1])
    weighted_rows = pypto.mul(expert_rows, weight_rows)
    pypto.set_vec_tile_shapes(1, 6, 640)
    weighted_slots = pypto.reshape(weighted_rows, [192, 6, 5120])
    slot_sum = pypto.sum(weighted_slots, 1, True)
    pypto.set_vec_tile_shapes(1, 640)
    routed = pypto.reshape(slot_sum, [192, 5120])
    output[:] = pypto.cast(
        pypto.add(routed, pypto.cast(residual, pypto.DT_FP32)), pypto.DT_BF16
    )


KERNELS = {
    24: weighted_return_24,
    96: weighted_return_96,
    192: weighted_return_192,
}


def build(tokens=192):
    """返回两个单次调用闭包及捕获外的 maxdiff 检查闭包。"""
    kernel = KERNELS[tokens]
    torch.npu.set_device(0)
    torch.manual_seed(0)
    device = "npu:0"

    expert_shape = (tokens, SLOTS, HIDDEN)
    output_shape = (tokens, HIDDEN)
    experts = torch.empty(expert_shape, device=device, dtype=torch.bfloat16)
    experts.uniform_(-1.0, 1.0)
    residual = torch.empty(output_shape, device=device, dtype=torch.bfloat16)
    residual.uniform_(-1.0, 1.0)
    logits = torch.randn(tokens, SLOTS, dtype=torch.float32)
    weights = torch.softmax(logits, dim=1).to(device)
    weight_columns = weights.view(tokens, SLOTS, 1)

    pto_output = torch.full_like(residual, float("nan"))
    cann_output = torch.full_like(residual, float("nan"))
    experts_fp32 = torch.empty_like(experts, dtype=torch.float32)
    residual_fp32 = torch.empty_like(residual, dtype=torch.float32)
    weighted_fp32 = torch.empty_like(experts_fp32)
    routed_fp32 = torch.empty_like(residual_fp32)
    result_fp32 = torch.empty_like(residual_fp32)

    def pto_fn():
        kernel(experts, weights, residual, pto_output)

    def cann_fn():
        experts_fp32.copy_(experts)
        residual_fp32.copy_(residual)
        torch.mul(experts_fp32, weight_columns, out=weighted_fp32)
        torch.sum(weighted_fp32, dim=1, out=routed_fp32)
        torch.add(routed_fp32, residual_fp32, out=result_fp32)
        cann_output.copy_(result_fp32)

    def check_fn():
        pto_fn()
        cann_fn()
        maxdiff = (pto_output.float() - cann_output.float()).abs().amax().item()
        return maxdiff if math.isfinite(maxdiff) else math.inf

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, choices=tuple(KERNELS), default=192)
    args = parser.parse_args()
    pto_fn, cann_fn, check_fn = build(args.tokens)
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=TOL)
