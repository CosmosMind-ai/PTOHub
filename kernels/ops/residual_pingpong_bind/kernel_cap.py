import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""Synthetic residual ping-pong benchmark, BF16[96, 5120], 40 layers."""

import math

import torch
import torch_npu

import cap_bench_lib


LAYERS = 40
ROWS = 96
HIDDEN = 5120
SHAPE = (ROWS, HIDDEN)
DTYPE = torch.bfloat16
EPS = 1e-6
TOL = 0.02


def build():
    torch.npu.set_device(0)
    generator = torch.Generator(device="cpu").manual_seed(0)

    def random_npu(shape):
        return torch.randn(shape, dtype=DTYPE, generator=generator).npu()

    def empty_npu():
        return torch.empty(SHAPE, dtype=DTYPE, device="npu:0")

    fixtures = (random_npu(SHAPE), random_npu(SHAPE))
    initial = empty_npu()
    initial.copy_(fixtures[0])

    updates = random_npu((LAYERS, ROWS, HIDDEN)).unbind(0)
    skips = random_npu((LAYERS, ROWS, HIDDEN)).unbind(0)
    weights = random_npu((LAYERS, HIDDEN)).unbind(0)
    layer_inputs = tuple(zip(updates, skips, weights))

    copy_source = empty_npu()
    copy_targets = tuple(empty_npu() for _ in range(LAYERS))
    banks = (empty_npu(), empty_npu())
    bound_targets = tuple(banks[layer & 1] for layer in range(LAYERS))
    cann_sum = empty_npu()
    pto_sum = empty_npu()

    def pto_fn():
        """Bind the producer directly; residual's last reader is the add."""
        hidden = initial
        for (update, skip, weight), residual in zip(layer_inputs, bound_targets):
            torch.add(hidden, update, out=residual)
            torch.add(residual, skip, out=pto_sum)
            hidden = torch_npu.npu_rms_norm(pto_sum, weight, epsilon=EPS)[0]
        return hidden

    def cann_fn():
        """Keep the standalone D2D copy before the same add and norm."""
        hidden = initial
        for (update, skip, weight), residual in zip(layer_inputs, copy_targets):
            torch.add(hidden, update, out=copy_source)
            residual.copy_(copy_source)
            torch.add(residual, skip, out=cann_sum)
            hidden = torch_npu.npu_rms_norm(cann_sum, weight, epsilon=EPS)[0]
        return hidden

    def check_fn():
        worst = 0.0
        for fixture in fixtures:
            initial.copy_(fixture)
            expected = cann_fn()
            actual = pto_fn()
            diff = (actual.float() - expected.float()).abs().max().item()
            worst = max(worst, diff if math.isfinite(diff) else math.inf)

        initial.copy_(fixtures[0])
        torch.npu.synchronize()
        return worst

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    print("SYNTHETIC residual_pingpong_bind: explicit copy vs direct CANN out")
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=TOL)
