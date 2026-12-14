import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""T=24/96 的无策略随机采样缩放微基准，不依赖 vllm-ascend runner。"""

import cap_bench_lib

import os

import torch
import torch_npu


VOCAB = 129280
TOL = 0.02


def _sample(scaled_logits, noise, tokens):
    """两路共用的随机采样尾链；不代表目标镜像的生产候选算子。"""
    probabilities = torch.softmax(scaled_logits, dim=-1, dtype=torch.float32)
    noise.exponential_(1.0)
    probabilities.div_(noise)
    torch.argmax(probabilities, dim=-1, out=tokens)


def build():
    rows = int(os.environ.get("PTO_SAMPLER_ROWS", "96"))
    if rows not in (24, 96):
        raise ValueError("PTO_SAMPLER_ROWS must be 24 or 96")

    torch.npu.set_device(0)
    shape = (rows, VOCAB)
    input_rng = torch.Generator(device="cpu").manual_seed(2026)
    inputs = tuple(
        torch.randn(shape, generator=input_rng, dtype=torch.float32)
        .to(torch.bfloat16)
        .npu()
        for _ in range(2)
    )
    logits = inputs[0].clone()

    temperatures = (0.625, 0.75, 0.875, 1.125, 1.25, 1.5)
    temperature_bf16 = torch.tensor(
        [temperatures[row % len(temperatures)] for row in range(rows)],
        dtype=torch.bfloat16,
    ).reshape(rows, 1).npu()
    temperature_fp32 = temperature_bf16.float()

    scaled_pto = torch.empty_like(logits)
    scaled_ref = torch.empty_like(logits)
    wide_ref = torch.empty_like(logits, dtype=torch.float32)
    divided_ref = torch.empty_like(wide_ref)
    noise_pto = torch.empty_like(wide_ref)
    noise_ref = torch.empty_like(wide_ref)
    tokens_pto = torch.empty((rows,), dtype=torch.long, device=logits.device)
    tokens_ref = torch.empty_like(tokens_pto)

    def pto_fn():
        torch.div(logits, temperature_bf16, out=scaled_pto)
        _sample(scaled_pto, noise_pto, tokens_pto)

    def cann_fn():
        wide_ref.copy_(logits)
        torch.div(wide_ref, temperature_fp32, out=divided_ref)
        scaled_ref.copy_(divided_ref)
        _sample(scaled_ref, noise_ref, tokens_ref)

    def check_fn():
        """只在捕获外运行；两步之间更换 logits，但不重置 RNG。"""
        torch.npu.synchronize()
        saved_state = torch.npu.get_rng_state().clone()

        def collect(step, scaled, tokens, initial_state):
            torch.npu.set_rng_state(initial_state)
            snapshots = []
            for input_logits in inputs:
                logits.copy_(input_logits)
                step()
                torch.npu.synchronize()
                snapshots.append((
                    scaled.cpu(),
                    tokens.cpu(),
                    torch.npu.get_rng_state().clone(),
                ))
            return snapshots

        try:
            torch.npu.manual_seed(731)
            initial_state = torch.npu.get_rng_state().clone()
            baseline = collect(cann_fn, scaled_ref, tokens_ref, initial_state)
            candidate = collect(pto_fn, scaled_pto, tokens_pto, initial_state)

            previous_state = initial_state
            maxdiff = 0.0
            for actual, expected in zip(candidate, baseline):
                actual_logits, actual_tokens, actual_state = actual
                expected_logits, expected_tokens, expected_state = expected
                if (
                    not torch.equal(actual_tokens, expected_tokens)
                    or not torch.equal(actual_state, expected_state)
                    or torch.equal(expected_state, previous_state)
                ):
                    return float("inf")
                previous_state = expected_state

                actual_fp32 = actual_logits.float()
                expected_fp32 = expected_logits.float()
                if not torch.isfinite(actual_fp32).all():
                    return float("inf")
                error = (actual_fp32 - expected_fp32).abs().amax()
                magnitude = expected_fp32.abs().amax().clamp_min(1e-6)
                maxdiff = max(maxdiff, (error / magnitude).item())

            return maxdiff if maxdiff < TOL else float("inf")
        finally:
            logits.copy_(inputs[0])
            torch.npu.synchronize()
            torch.npu.set_rng_state(saved_state)

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    cap_bench_lib.verdict(pto_fn, cann_fn, check_fn(), tol=TOL)
