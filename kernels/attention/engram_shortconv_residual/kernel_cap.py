import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""engram_shortconv_residual：FULL_DECODE_ONLY，M=24，H=5120，三抽头。

测试契约：history 按 [t-2, t-1, t] 排列，weight 同序，无 bias。
方向未指定激活，本档固定为 ReLU；若生产使用 SiLU，不可直接替换。
两路均按 FP32 卷积累加、激活和残差相加，最终写入持久 BF16 输出。

20 us 是待测筛选线，不是实测结果。胜负由 harness 的 NPUGraph
replay 设备时间判定；CANN 路径计入卷积、后处理和最终输出写入。
"""

import math

import torch
import torch.nn.functional as functional
import torch_npu
import pypto

import cap_bench_lib


TAPS, ROWS, HIDDEN = 3, 24, 5120


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def shortconv_pto(
    history: pypto.Tensor((TAPS, ROWS, HIDDEN), pypto.DT_BF16),
    weight: pypto.Tensor((TAPS, HIDDEN), pypto.DT_BF16),
    residual: pypto.Tensor((ROWS, HIDDEN), pypto.DT_BF16),
    output: pypto.Tensor((ROWS, HIDDEN), pypto.DT_BF16),
):
    pypto.set_vec_tile_shapes(4, 1024)
    planes = pypto.reshape(history, [72, 5120])

    oldest = pypto.cast(planes[0:24, :], pypto.DT_FP32)
    middle = pypto.cast(planes[24:48, :], pypto.DT_FP32)
    newest = pypto.cast(planes[48:72, :], pypto.DT_FP32)
    weight_oldest = pypto.cast(weight[0:1, :], pypto.DT_FP32)
    weight_middle = pypto.cast(weight[1:2, :], pypto.DT_FP32)
    weight_newest = pypto.cast(weight[2:3, :], pypto.DT_FP32)

    acc = pypto.mul(oldest, weight_oldest)
    acc = pypto.add(acc, pypto.mul(middle, weight_middle))
    acc = pypto.add(acc, pypto.mul(newest, weight_newest))
    activated = pypto.mul(pypto.add(acc, pypto.abs(acc)), 0.5)
    result = pypto.add(activated, pypto.cast(residual, pypto.DT_FP32))
    output[:] = pypto.cast(result, pypto.DT_BF16)


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)
    device = torch.device("npu:0")
    dtype = torch.bfloat16

    history = torch.empty((TAPS, ROWS, HIDDEN), device=device, dtype=dtype)
    weight = torch.empty((TAPS, HIDDEN), device=device, dtype=dtype)
    residual = torch.empty((ROWS, HIDDEN), device=device, dtype=dtype)
    history.uniform_(-1.0, 1.0)
    weight.uniform_(-0.5, 0.5)
    residual.uniform_(-0.5, 0.5)

    output_pto = torch.empty_like(residual)
    output_cann = torch.empty_like(residual)

    def pto_fn():
        shortconv_pto(history, weight, residual, output_pto)

    def cann_fn():
        conv_input = history.permute(1, 2, 0).unsqueeze(2).float()
        conv_weight = weight.transpose(0, 1).unsqueeze(1).unsqueeze(2).float()
        conv = functional.conv2d(conv_input, conv_weight, groups=HIDDEN)
        activated = torch.relu(conv.reshape(ROWS, HIDDEN))
        output_cann.copy_(torch.add(activated, residual.float()))

    def check_fn():
        pto_fn()
        cann_fn()
        maxdiff = (output_pto.float() - output_cann.float()).abs().amax().item()
        return maxdiff if math.isfinite(maxdiff) else math.inf

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=0.008)
