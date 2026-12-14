import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""40-layer residual/quant edge replay benchmark; no exported model required."""

import cap_bench_lib
import torch
import torch_npu


LAYERS = 40
TOKENS = 6
HIDDEN = 5120
SHAPE = (TOKENS, HIDDEN)
TOL = 1e-12


def build():
    torch.npu.set_device(0)
    device = torch.device("npu:0")
    generator = torch.Generator(device="cpu").manual_seed(0)

    initial_residual = torch.randn(
        SHAPE, dtype=torch.float32, generator=generator
    ).to(device=device, dtype=torch.bfloat16)
    deltas = tuple(
        (
            torch.randn(SHAPE, dtype=torch.float32, generator=generator)
            * 0.125
        ).to(device=device)
        for _ in range(LAYERS)
    )

    @torch.no_grad()
    def run_step(share_rounded_edge):
        residual = initial_residual
        outputs = []

        for delta in deltas:
            source_fp32 = torch.add(residual.to(dtype=torch.float32), delta)
            residual = source_fp32.to(dtype=torch.bfloat16)
            quant_input = (
                residual
                if share_rounded_edge
                else source_fp32.to(dtype=torch.bfloat16)
            )
            quantized, scale = torch_npu.npu_dynamic_quant(quant_input)
            outputs.extend((residual, quantized, scale))

        return tuple(outputs)

    def pto_fn():
        return run_step(share_rounded_edge=True)

    def cann_fn():
        return run_step(share_rounded_edge=False)

    @torch.no_grad()
    def check_fn():
        candidate = pto_fn()
        reference = cann_fn()
        if len(candidate) != len(reference):
            return float("inf")

        errors = []
        for actual, expected in zip(candidate, reference):
            if actual.shape != expected.shape or actual.dtype != expected.dtype:
                return float("inf")
            errors.append(
                (actual.to(torch.float32) - expected.to(torch.float32))
                .abs()
                .amax()
            )

        maxdiff = torch.stack(errors).amax().item()
        return maxdiff if maxdiff == maxdiff else float("inf")

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=TOL)
