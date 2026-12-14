import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""kernel_cap.py — engram 双稠密分支到残差输出的静态 replay 候选。"""
import os

import torch
import torch_npu
import pypto

import cap_bench_lib


TOKENS = int(os.environ.get("CAP_T", "192"))
if TOKENS not in (24, 96, 192):
    raise ValueError("CAP_T must be 24, 96, or 192")

HIDDEN = 5120
TAPS = 4
EPSILON = 1e-6


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def branch_join_p(
    window: pypto.Tensor((TOKENS, HIDDEN, TAPS), pypto.DT_BF16),
    weight: pypto.Tensor((HIDDEN, TAPS), pypto.DT_BF16),
    hidden: pypto.Tensor((TOKENS, HIDDEN), pypto.DT_BF16),
    norm_weight: pypto.Tensor((HIDDEN,), pypto.DT_BF16),
    output: pypto.Tensor((TOKENS, HIDDEN), pypto.DT_BF16),
):
    pypto.set_vec_tile_shapes(1, 1280)
    trunk = pypto.rms_norm(hidden, norm_weight, epsilon=EPSILON)

    pypto.set_vec_tile_shapes(1, 5120)
    samples = pypto.reshape(window, [TOKENS, HIDDEN * TAPS])
    coeff = pypto.reshape(weight, [1, HIDDEN * TAPS])
    products = pypto.mul(
        pypto.cast(samples, pypto.DT_FP32),
        pypto.cast(coeff, pypto.DT_FP32),
    )

    pypto.set_vec_tile_shapes(1280, 4)
    lanes = pypto.reshape(products, [TOKENS * HIDDEN, TAPS])
    tap_sum = pypto.sum(lanes, -1)

    pypto.set_vec_tile_shapes(1, 1280)
    conv = pypto.cast(pypto.reshape(tap_sum, [TOKENS, HIDDEN]), pypto.DT_BF16)
    output[:] = pypto.cast(
        pypto.add(pypto.cast(trunk, pypto.DT_FP32),
                  pypto.cast(conv, pypto.DT_FP32)),
        pypto.DT_BF16,
    )


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)
    device = torch.device("npu:0")
    dtype = torch.bfloat16

    def dyadic(shape):
        return torch.randint(-8, 9, shape, device=device).to(dtype).mul_(0.125)

    window = dyadic((TOKENS, HIDDEN, TAPS))
    weight = dyadic((HIDDEN, TAPS))
    conv_weight = weight.view(HIDDEN, 1, TAPS)
    hidden = torch.randn((TOKENS, HIDDEN), device=device, dtype=dtype)
    norm_weight = dyadic((HIDDEN,))

    pto_output = torch.empty_like(hidden)
    cann_output = torch.empty_like(hidden)
    cann_side = torch.npu.Stream()
    inputs_ready = torch.npu.Event()
    conv_done = torch.npu.Event()

    def pto_fn():
        branch_join_p(window, weight, hidden, norm_weight, pto_output)

    def cann_fn():
        caller = torch.npu.current_stream()
        inputs_ready.record(caller)
        with torch.npu.stream(cann_side):
            cann_side.wait_event(inputs_ready)
            conv = torch.nn.functional.conv1d(
                window, conv_weight, bias=None, groups=HIDDEN
            ).view(TOKENS, HIDDEN)
            conv_done.record(cann_side)

        trunk = torch_npu.npu_rms_norm(hidden, norm_weight, epsilon=EPSILON)[0]
        caller.wait_event(conv_done)
        torch.add(trunk, conv, out=cann_output)
        conv.record_stream(caller)

    def check_fn():
        pto_fn()
        cann_fn()
        torch.npu.synchronize()
        return (pto_output.float() - cann_output.float()).abs().max().item()

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=0.02)
