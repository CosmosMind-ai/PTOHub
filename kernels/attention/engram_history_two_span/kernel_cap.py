import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""Engram 固定相位短卷积候选：T=24，W=2，C=5120，BF16。

原生环形布局为 [W, T, C]，phase 指向最老的历史平面，
同一次调用的所有行必须同相位。计算顺序为 oldest、recent、current，
无 bias、dilation=1。只替换窗口准备与卷积，不接管表索引或状态提交。
生产调用方必须在卷积读完后才能覆盖最老平面。
"""

import os

import cap_bench_lib
import pypto
import torch
import torch_npu


TOKENS = 24
CHANNELS = 5120
HISTORY = 2
HISTORY_ROWS = HISTORY * TOKENS
TAPS = HISTORY + 1
TOL = 0.02


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def shortconv_one_span(
    history: pypto.Tensor((HISTORY_ROWS, CHANNELS), pypto.DT_BF16),
    current: pypto.Tensor((TOKENS, CHANNELS), pypto.DT_BF16),
    oldest_weight: pypto.Tensor((1, CHANNELS), pypto.DT_BF16),
    recent_weight: pypto.Tensor((1, CHANNELS), pypto.DT_BF16),
    current_weight: pypto.Tensor((1, CHANNELS), pypto.DT_BF16),
    output: pypto.Tensor((TOKENS, CHANNELS), pypto.DT_BF16),
):
    pypto.set_vec_tile_shapes(2, 1024)
    oldest_product = pypto.mul(
        pypto.cast(history[0:TOKENS, :], pypto.DT_FP32),
        pypto.cast(oldest_weight, pypto.DT_FP32),
    )
    recent_product = pypto.mul(
        pypto.cast(history[TOKENS:HISTORY_ROWS, :], pypto.DT_FP32),
        pypto.cast(recent_weight, pypto.DT_FP32),
    )
    current_product = pypto.mul(
        pypto.cast(current, pypto.DT_FP32),
        pypto.cast(current_weight, pypto.DT_FP32),
    )
    total = pypto.add(pypto.add(oldest_product, recent_product), current_product)
    output[:] = pypto.cast(total, pypto.DT_BF16)


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def shortconv_two_spans(
    oldest: pypto.Tensor((TOKENS, CHANNELS), pypto.DT_BF16),
    recent: pypto.Tensor((TOKENS, CHANNELS), pypto.DT_BF16),
    current: pypto.Tensor((TOKENS, CHANNELS), pypto.DT_BF16),
    oldest_weight: pypto.Tensor((1, CHANNELS), pypto.DT_BF16),
    recent_weight: pypto.Tensor((1, CHANNELS), pypto.DT_BF16),
    current_weight: pypto.Tensor((1, CHANNELS), pypto.DT_BF16),
    output: pypto.Tensor((TOKENS, CHANNELS), pypto.DT_BF16),
):
    pypto.set_vec_tile_shapes(2, 1024)
    oldest_product = pypto.mul(
        pypto.cast(oldest, pypto.DT_FP32),
        pypto.cast(oldest_weight, pypto.DT_FP32),
    )
    recent_product = pypto.mul(
        pypto.cast(recent, pypto.DT_FP32),
        pypto.cast(recent_weight, pypto.DT_FP32),
    )
    current_product = pypto.mul(
        pypto.cast(current, pypto.DT_FP32),
        pypto.cast(current_weight, pypto.DT_FP32),
    )
    total = pypto.add(pypto.add(oldest_product, recent_product), current_product)
    output[:] = pypto.cast(total, pypto.DT_BF16)


def build():
    phase = int(os.environ.get("HBG_PHASE", "1"))
    if phase not in (0, 1):
        raise ValueError("HBG_PHASE must be 0 or 1 for W=2")

    torch.npu.set_device(0)
    torch.manual_seed(0)
    options = {"device": "npu:0", "dtype": torch.bfloat16}
    ring = torch.randn(HISTORY, TOKENS, CHANNELS, **options)
    current = torch.randn(TOKENS, CHANNELS, **options)
    weight = torch.randn(CHANNELS, 1, TAPS, **options)

    tap_weights = tuple(
        weight[:, 0, tap].contiguous().view(1, CHANNELS)
        for tap in range(TAPS)
    )
    output_pto = torch.empty_like(current)
    output_cann = torch.empty_like(current)
    output_ncl = output_cann.view(TOKENS, CHANNELS, 1)

    current_plane = current.unsqueeze(0)
    window = torch.empty(TAPS, TOKENS, CHANNELS, **options)
    window_ncl = window.permute(1, 2, 0)

    if phase == 0:
        whole = ring.view(HISTORY_ROWS, CHANNELS)

        def pto_fn():
            shortconv_one_span(whole, current, *tap_weights, output_pto)

        def prepare_window():
            torch.cat((ring, current_plane), dim=0, out=window)

    else:
        oldest = ring[1]
        recent = ring[0]

        def pto_fn():
            shortconv_two_spans(oldest, recent, current, *tap_weights, output_pto)

        def prepare_window():
            ordered = torch.roll(ring, shifts=-1, dims=0)
            torch.cat((ordered, current_plane), dim=0, out=window)

    def cann_fn():
        prepare_window()
        torch.ops.aten.convolution.out(
            window_ncl,
            weight,
            None,
            [1],
            [0],
            [1],
            False,
            [0],
            CHANNELS,
            out=output_ncl,
        )

    def check_fn():
        pto_fn()
        cann_fn()
        max_error = (output_pto.float() - output_cann.float()).abs().max()
        torch.npu.synchronize()
        return max_error.item()

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=TOL)
