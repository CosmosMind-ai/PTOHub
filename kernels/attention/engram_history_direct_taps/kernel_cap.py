import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""Engram decode direct taps: T=96, W=2, C=5120, oldest tap first."""

import torch
import torch_npu
import pypto

import cap_bench_lib


T, W, C = 96, 2, 5120
EXACT_BF16_TOL = 1e-42


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def direct_taps_p(
    history: pypto.Tensor((T, W, C), pypto.DT_BF16),
    current: pypto.Tensor((T, C), pypto.DT_BF16),
    weight_old: pypto.Tensor((1, C), pypto.DT_BF16),
    weight_recent: pypto.Tensor((1, C), pypto.DT_BF16),
    weight_current: pypto.Tensor((1, C), pypto.DT_BF16),
    output: pypto.Tensor((T, C), pypto.DT_BF16),
    next_history: pypto.Tensor((T, W, C), pypto.DT_BF16),
):
    pypto.set_vec_tile_shapes(4, 1, 640)
    old = history[:, 0:1, :]
    recent = history[:, 1:2, :]
    next_history[:, 0:1, :] = recent
    next_history[:, 1:2, :] = pypto.reshape(current, [T, 1, C])

    pypto.set_vec_tile_shapes(4, 640)
    old_fp32 = pypto.cast(pypto.reshape(old, [T, C]), pypto.DT_FP32)
    recent_fp32 = pypto.cast(pypto.reshape(recent, [T, C]), pypto.DT_FP32)
    current_fp32 = pypto.cast(current, pypto.DT_FP32)

    prod_old = pypto.mul(old_fp32, pypto.cast(weight_old, pypto.DT_FP32))
    prod_recent = pypto.mul(recent_fp32, pypto.cast(weight_recent, pypto.DT_FP32))
    prod_current = pypto.mul(current_fp32, pypto.cast(weight_current, pypto.DT_FP32))
    accum = pypto.add(prod_old, prod_recent)
    output[:] = pypto.cast(pypto.add(accum, prod_current), pypto.DT_BF16)


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)

    def rand_bf16(*shape):
        return torch.randn(*shape, dtype=torch.bfloat16).npu()

    history = rand_bf16(T, W, C)
    current = rand_bf16(T, C)
    weight_old = rand_bf16(1, C)
    weight_recent = rand_bf16(1, C)
    weight_current = rand_bf16(1, C)

    output_pto = torch.empty_like(current)
    output_cann = torch.empty_like(current)
    next_pto = torch.empty_like(history)
    next_cann = torch.empty_like(history)

    def pto_fn():
        direct_taps_p(
            history, current, weight_old, weight_recent, weight_current,
            output_pto, next_pto,
        )

    def cann_fn():
        packed = history.unfold(1, W, 1).contiguous()
        prod_old = packed[:, 0, :, 0].float() * weight_old.float()
        prod_recent = packed[:, 0, :, 1].float() * weight_recent.float()
        prod_current = current.float() * weight_current.float()
        output_cann.copy_((prod_old + prod_recent) + prod_current)
        next_cann[:, 0, :].copy_(history[:, 1, :])
        next_cann[:, 1, :].copy_(current)

    def bit_exact_maxdiff(actual, expected):
        actual_cpu = actual.cpu()
        expected_cpu = expected.cpu()
        if not torch.isfinite(actual_cpu).all() or not torch.isfinite(expected_cpu).all():
            return float("inf")
        if torch.equal(actual_cpu.view(torch.int16), expected_cpu.view(torch.int16)):
            return 0.0
        diff = (actual_cpu.float() - expected_cpu.float()).abs().max().item()
        return diff if diff != 0.0 else float("inf")

    def check_frame():
        pto_fn()
        cann_fn()
        return max(
            bit_exact_maxdiff(output_pto, output_cann),
            bit_exact_maxdiff(next_pto, next_cann),
        )

    def check_fn():
        first_diff = check_frame()
        if first_diff != 0.0:
            return first_diff

        saved_history = history.clone()
        saved_current = current.clone()
        try:
            history.copy_(next_cann)
            current.neg_()
            return check_frame()
        finally:
            history.copy_(saved_history)
            current.copy_(saved_current)

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=EXACT_BF16_TOL)
