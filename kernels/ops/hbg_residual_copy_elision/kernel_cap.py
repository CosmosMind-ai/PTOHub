import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""kernel_cap.py — 残差直写的 40 层捕获验证件，CAP_T=96/192。"""

import os

import torch
import torch_npu
import pypto

import cap_bench_lib


HIDDEN = 5120
LAYERS = 40
EPS = 1e-6
VERDICT_TOL = 1e-6


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def consume_96(
    residual: pypto.Tensor((96, HIDDEN), pypto.DT_BF16),
    weight: pypto.Tensor((HIDDEN,), pypto.DT_BF16),
    output: pypto.Tensor((96, HIDDEN), pypto.DT_BF16),
):
    pypto.set_vec_tile_shapes(4, 1280)
    output[:] = pypto.rms_norm(residual, weight, epsilon=EPS)


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def consume_192(
    residual: pypto.Tensor((192, HIDDEN), pypto.DT_BF16),
    weight: pypto.Tensor((HIDDEN,), pypto.DT_BF16),
    output: pypto.Tensor((192, HIDDEN), pypto.DT_BF16),
):
    pypto.set_vec_tile_shapes(4, 1280)
    output[:] = pypto.rms_norm(residual, weight, epsilon=EPS)


def build():
    tokens = int(os.environ.get("CAP_T", "192"))
    if tokens not in (96, 192):
        raise ValueError("CAP_T must be 96 or 192")
    consume = consume_96 if tokens == 96 else consume_192

    torch.npu.set_device(0)
    torch.manual_seed(0)
    shape = (tokens, HIDDEN)
    original = torch.randn(shape, dtype=torch.bfloat16).npu()
    alternate = torch.randn(shape, dtype=torch.bfloat16).npu()
    source = original.clone()
    weight = torch.randn(HIDDEN, dtype=torch.bfloat16).npu()
    increments = tuple(
        torch.randn(shape, dtype=torch.bfloat16).npu()
        for _ in range(LAYERS - 1)
    )
    staging = torch.empty_like(source)

    def allocate_views():
        """每层使用独立存储；视图连续、零偏移，且在捕获前建立。"""
        return tuple(
            torch.empty_like(source).view(shape) for _ in range(LAYERS)
        )

    pto_views = allocate_views()
    cann_views = allocate_views()

    def bind_steps(views):
        residuals = (source,) + views[:-2]
        return tuple(zip(residuals, increments, views[:-1]))

    pto_steps = bind_steps(pto_views)
    cann_steps = bind_steps(cann_views)
    pto_tail = (pto_views[-2], weight, pto_views[-1])
    cann_tail = (cann_views[-2], weight, cann_views[-1])

    def pto_fn():
        for residual, increment, target in pto_steps:
            torch.add(residual, increment, out=target)
        consume(*pto_tail)

    def cann_fn():
        for residual, increment, target in cann_steps:
            torch.add(residual, increment, out=staging)
            target.copy_(staging)
        consume(*cann_tail)

    def check_fn():
        """捕获前对拍；非有限值或任意位差异用 +inf 表示拒绝。"""
        observed_output = None
        try:
            for probe in (original, alternate):
                source.copy_(probe)
                pto_fn()
                cann_fn()
                torch.npu.synchronize()

                actual = torch.stack(pto_views).cpu()
                expected = torch.stack(cann_views).cpu()
                if not torch.isfinite(expected.float()).all().item():
                    return float("inf")
                if not torch.equal(
                    actual.view(torch.int16), expected.view(torch.int16)
                ):
                    return float("inf")

                output_bits = actual[-1].view(torch.int16)
                if observed_output is not None and torch.equal(
                    observed_output, output_bits
                ):
                    return float("inf")
                observed_output = output_bits.clone()
        finally:
            source.copy_(original)
            torch.npu.synchronize()
        return 0.0

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=VERDICT_TOL)
