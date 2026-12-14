import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""Dense temperature softmax 的独立 NPUGraph replay 初筛。

运行示例：
    PTO_CAPTURE_T=96 PTO_CAPTURE_V=129280 python kernel_cap.py

每个进程只编译一个静态形状。CANN 对照返回 softmax 自身的输出，
不为对齐 PyPTO 的显式输出缓冲而额外计入一次 dense copy。
本脚本不运行采样，不修改生产 RNG，也不判定生产晋级。
"""

import math
import os

import torch
import torch_npu
import pypto

import cap_bench_lib


CAPTURE_ROWS = (6, 24, 96, 192)
ROWS = int(os.environ.get("PTO_CAPTURE_T", "192"))
VOCAB = int(os.environ.get("PTO_CAPTURE_V", "129280"))
TOL = 0.02

if ROWS not in CAPTURE_ROWS:
    raise ValueError(f"PTO_CAPTURE_T must be one of {CAPTURE_ROWS}")
if VOCAB <= 0:
    raise ValueError("PTO_CAPTURE_V must be positive")


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def dense_temp_prob(
    logits: pypto.Tensor((ROWS, VOCAB), pypto.DT_BF16),
    temperature: pypto.Tensor((ROWS, 1), pypto.DT_FP32),
    probabilities: pypto.Tensor((ROWS, VOCAB), pypto.DT_FP32),
):
    pypto.set_vec_tile_shapes(1, 1024)
    logits_fp32 = pypto.cast(logits, pypto.DT_FP32)
    scaled = pypto.div(logits_fp32, temperature)
    probabilities[:] = pypto.softmax(scaled, -1)


def build():
    torch.npu.set_device(0)
    device = torch.device("npu:0")
    generator = torch.Generator(device="cpu").manual_seed(0)
    logits = torch.randn(
        (ROWS, VOCAB),
        dtype=torch.bfloat16,
        device="cpu",
        generator=generator,
    ).to(device)
    temperature = torch.linspace(
        0.65, 1.45, steps=ROWS, dtype=torch.float32, device="cpu"
    ).reshape(ROWS, 1).to(device)
    pto_probs = torch.empty((ROWS, VOCAB), dtype=torch.float32, device=device)

    def pto_fn():
        dense_temp_prob(logits, temperature, pto_probs)

    def cann_fn():
        logits_fp32 = logits.float()
        scaled = torch.div(logits_fp32, temperature)
        return torch.softmax(scaled, dim=-1)

    def check_fn():
        pto_fn()
        ref = cann_fn()
        row_peak = ref.amax(dim=-1)
        row_error = (pto_probs - ref).abs().amax(dim=-1)
        maxdiff = (row_error / row_peak).amax().item()
        if not math.isfinite(maxdiff) or maxdiff >= TOL:
            return math.inf
        return maxdiff

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=TOL)
