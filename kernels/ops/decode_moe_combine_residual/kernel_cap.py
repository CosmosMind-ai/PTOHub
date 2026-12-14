import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""kernel_cap.py — FULL_DECODE_ONLY 的 decode_moe_combine_residual。

生产准入：先从官方 EP combine 的实际图和张量 ABI 确认，边界已经物化
连续、按 token 对齐且尚未乘权的 BF16 [T,6,5120]。路由权重必须是同槽序
的现有 FP32 [T,6]，残差与下游输出为 BF16 [T,5120]。若没有这个布局，
或权重已乘、六路已归并，则不立项；不为 PTO 增加重排、拷贝或权重转换。

精度契约：FP32 乘权、六路求和及残差加法，只在写回时舍入为 BF16。
若官方链有中间 BF16 舍入、不同的有效槽处理或额外消费者，不直接替换。
padding token/slot 沿用官方语义；零权重不能屏蔽未初始化数据或 NaN。

直接运行是 NPU 合成初筛，默认 T=192，可用 --tokens 24/96/192。
生产对照通过 build(boundary=...) 绑定官方原链和持久张量；合成 CANN
链不冒充官方链。30 us@192 仅是待测预算，不是基线结果。最终只认同图
替换后的 replay 设备时间：capturable=1 且 pto_us < cann_us。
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
def combine_24(
    expert: pypto.Tensor((24, SLOTS, HIDDEN), pypto.DT_BF16),
    weight: pypto.Tensor((24, SLOTS), pypto.DT_FP32),
    residual: pypto.Tensor((24, HIDDEN), pypto.DT_BF16),
    output: pypto.Tensor((24, HIDDEN), pypto.DT_BF16),
):
    pypto.set_vec_tile_shapes(6, 512)
    rows = pypto.reshape(expert, [144, HIDDEN])
    scales = pypto.reshape(weight, [144, 1])
    weighted = pypto.mul(pypto.cast(rows, pypto.DT_FP32), scales)

    pypto.set_vec_tile_shapes(1, 6, 512)
    slots = pypto.reshape(weighted, [24, SLOTS, HIDDEN])
    combined = pypto.sum(slots, 1)

    pypto.set_vec_tile_shapes(1, 512)
    result = pypto.add(combined, pypto.cast(residual, pypto.DT_FP32))
    output[:] = pypto.cast(result, pypto.DT_BF16)


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def combine_96(
    expert: pypto.Tensor((96, SLOTS, HIDDEN), pypto.DT_BF16),
    weight: pypto.Tensor((96, SLOTS), pypto.DT_FP32),
    residual: pypto.Tensor((96, HIDDEN), pypto.DT_BF16),
    output: pypto.Tensor((96, HIDDEN), pypto.DT_BF16),
):
    pypto.set_vec_tile_shapes(6, 512)
    rows = pypto.reshape(expert, [576, HIDDEN])
    scales = pypto.reshape(weight, [576, 1])
    weighted = pypto.mul(pypto.cast(rows, pypto.DT_FP32), scales)

    pypto.set_vec_tile_shapes(1, 6, 512)
    slots = pypto.reshape(weighted, [96, SLOTS, HIDDEN])
    combined = pypto.sum(slots, 1)

    pypto.set_vec_tile_shapes(1, 512)
    result = pypto.add(combined, pypto.cast(residual, pypto.DT_FP32))
    output[:] = pypto.cast(result, pypto.DT_BF16)


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def combine_192(
    expert: pypto.Tensor((192, SLOTS, HIDDEN), pypto.DT_BF16),
    weight: pypto.Tensor((192, SLOTS), pypto.DT_FP32),
    residual: pypto.Tensor((192, HIDDEN), pypto.DT_BF16),
    output: pypto.Tensor((192, HIDDEN), pypto.DT_BF16),
):
    pypto.set_vec_tile_shapes(6, 512)
    rows = pypto.reshape(expert, [1152, HIDDEN])
    scales = pypto.reshape(weight, [1152, 1])
    weighted = pypto.mul(pypto.cast(rows, pypto.DT_FP32), scales)

    pypto.set_vec_tile_shapes(1, 6, 512)
    slots = pypto.reshape(weighted, [192, SLOTS, HIDDEN])
    combined = pypto.sum(slots, 1)

    pypto.set_vec_tile_shapes(1, 512)
    result = pypto.add(combined, pypto.cast(residual, pypto.DT_FP32))
    output[:] = pypto.cast(result, pypto.DT_BF16)


KERNELS = {24: combine_24, 96: combine_96, 192: combine_192}


def _synthetic_boundary(tokens):
    """分配合成输入和持久输出；计时包含 CANN 链的全部算术及 dtype 转换。"""
    torch.npu.set_device(0)
    device = torch.device("npu:0")
    generator = torch.Generator(device="cpu").manual_seed(0)
    expert_shape = (tokens, SLOTS, HIDDEN)
    output_shape = (tokens, HIDDEN)

    expert = (2 * torch.rand(expert_shape, generator=generator) - 1).to(
        device=device, dtype=torch.bfloat16
    )
    residual = (2 * torch.rand(output_shape, generator=generator) - 1).to(
        device=device, dtype=torch.bfloat16
    )
    weight_host = torch.rand((tokens, SLOTS), generator=generator)
    weight_host[::4, -1] = 0
    weight_host[1::4, :-1] = 0
    weight = (weight_host / weight_host.sum(dim=1, keepdim=True)).to(device)
    weight_column = weight.unsqueeze(-1)

    pto_output = torch.empty(output_shape, device=device, dtype=torch.bfloat16)
    cann_output = torch.empty_like(pto_output)
    expert_f32 = torch.empty(expert_shape, device=device, dtype=torch.float32)
    weighted = torch.empty_like(expert_f32)
    combined = torch.empty(output_shape, device=device, dtype=torch.float32)
    residual_f32 = torch.empty_like(combined)
    result_f32 = torch.empty_like(combined)

    def cann_fn():
        expert_f32.copy_(expert)
        torch.mul(expert_f32, weight_column, out=weighted)
        torch.sum(weighted, dim=(1,), out=combined)
        residual_f32.copy_(residual)
        torch.add(combined, residual_f32, out=result_f32)
        cann_output.copy_(result_f32)

    return expert, weight, residual, pto_output, cann_output, cann_fn


def build(tokens=192, *, boundary=None):
    """返回 (pto_fn, cann_fn, check_fn)。

    生产 boundary = (expert, weight, residual, pto_output, cann_output, cann_fn)。
    cann_fn 必须是消费相同输入并写入 cann_output 的官方原链，无额外拷贝；
    两侧输出均由调用方持有，并且不与输入或彼此共享存储。形状校验不能证明
    token/slot 语义，须在绑定前从官方生产图确认。
    """
    if tokens not in KERNELS:
        raise ValueError("tokens must be one of 24, 96, 192")
    kernel = KERNELS[tokens]
    if boundary is None:
        boundary = _synthetic_boundary(tokens)

    expert, weight, residual, pto_output, cann_output, cann_fn = boundary
    output_shape = (tokens, HIDDEN)
    for name, tensor, shape, dtype in (
        ("expert", expert, (tokens, SLOTS, HIDDEN), torch.bfloat16),
        ("weight", weight, (tokens, SLOTS), torch.float32),
        ("residual", residual, output_shape, torch.bfloat16),
        ("pto_output", pto_output, output_shape, torch.bfloat16),
        ("cann_output", cann_output, output_shape, torch.bfloat16),
    ):
        if (
            tuple(tensor.shape) != shape
            or tensor.dtype != dtype
            or tensor.device.type != "npu"
            or tensor.device != expert.device
            or not tensor.is_contiguous()
        ):
            raise ValueError(f"{name}: expected contiguous {dtype} {shape} on {expert.device}")

    tensors = (expert, weight, residual, pto_output, cann_output)
    storage_ptrs = [tensor.untyped_storage().data_ptr() for tensor in tensors]
    if (
        storage_ptrs[-2] in storage_ptrs[:-2]
        or storage_ptrs[-1] in storage_ptrs[:-1]
    ):
        raise ValueError("output buffers must not alias inputs or each other")

    def pto_fn():
        kernel(expert, weight, residual, pto_output)

    def check_fn():
        pto_output.fill_(float("nan"))
        cann_output.fill_(float("nan"))
        pto_fn()
        cann_fn()
        maxdiff = (pto_output.float() - cann_output.float()).abs().max().item()
        return maxdiff if math.isfinite(maxdiff) else float("inf")

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, choices=tuple(KERNELS), default=192)
    args = parser.parse_args()
    pto_fn, cann_fn, check_fn = build(args.tokens)
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=TOL)
