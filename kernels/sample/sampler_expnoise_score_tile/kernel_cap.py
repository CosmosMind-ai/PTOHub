import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""sampler_expnoise_score_tile 的独立 NPUGraph 基准。"""

import os

import torch
import torch_npu
import pypto

import cap_bench_lib


CAPTURE_ROWS = (24, 96, 192)
DEFAULT_VOCAB = 129280
TILE_COLS = 1280
TOL = 0.02


def make_score_kernel(shape, logits_dtype):
    if logits_dtype == torch.bfloat16:
        input_dtype = pypto.DT_BF16
    elif logits_dtype == torch.float16:
        input_dtype = pypto.DT_FP16
    else:
        raise ValueError("logits must be BF16 or FP16")

    @pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
    def write_scores(
        logits: pypto.Tensor(shape, input_dtype),
        noise: pypto.Tensor(shape, pypto.DT_FP32),
        score: pypto.Tensor(shape, pypto.DT_FP32),
    ):
        pypto.set_vec_tile_shapes(1, TILE_COLS)
        logits_fp32 = pypto.cast(logits, pypto.DT_FP32)
        probability = pypto.softmax(logits_fp32, -1)
        score[:] = pypto.div(probability, noise)

    return write_scores


def load_samples():
    fixture_path = os.environ.get("SAMPLER_CAPTURE_FIXTURE")
    if fixture_path:
        fixture = torch.load(fixture_path, map_location="cpu", weights_only=True)
        return (
            (fixture["logits"], fixture["noise"]),
            (fixture["replay_logits"], fixture["replay_noise"]),
        )

    rows = int(os.environ.get("SAMPLER_T", "192"))
    vocab = int(os.environ.get("SAMPLER_V", str(DEFAULT_VOCAB)))
    if rows not in CAPTURE_ROWS or vocab <= 0:
        raise ValueError("SAMPLER_T must be 24, 96 or 192; SAMPLER_V must be positive")

    generator = torch.Generator(device="cpu").manual_seed(0)
    shape = (rows, vocab)
    samples = []
    for _ in range(2):
        logits = torch.randn(shape, dtype=torch.float32, generator=generator)
        noise = torch.empty(shape, dtype=torch.float32)
        noise.exponential_(1.0, generator=generator)
        samples.append((logits.to(torch.bfloat16), noise))
    return tuple(samples)


def max_relative_diff(actual, reference):
    if not (torch.isfinite(actual) & torch.isfinite(reference)).all().item():
        return float("inf")
    scale = reference.abs().clamp_min(torch.finfo(torch.float32).tiny)
    return ((actual - reference).abs() / scale).amax().item()


def build():
    torch.npu.set_device(0)
    samples = load_samples()
    first_logits, first_noise = samples[0]
    shape = tuple(first_logits.shape)
    logits_dtype = first_logits.dtype
    if len(shape) != 2 or shape[0] not in CAPTURE_ROWS or shape[1] <= 0:
        raise ValueError("expected rank-2 logits with T in (24, 96, 192)")
    for sample_logits, sample_noise in samples:
        if (
            tuple(sample_logits.shape) != shape
            or tuple(sample_noise.shape) != shape
            or sample_logits.dtype != logits_dtype
            or sample_noise.dtype != torch.float32
            or not sample_logits.is_contiguous()
            or not sample_noise.is_contiguous()
        ):
            raise ValueError("both steps must match the same contiguous sampler ABI")

    write_scores = make_score_kernel(shape, logits_dtype)
    logits = first_logits.npu()
    noise = first_noise.npu()
    pto_score = torch.empty_like(noise)

    def pto_fn():
        write_scores(logits, noise, pto_score)

    def cann_fn():
        probability = torch.softmax(logits.float(), dim=-1)
        return probability.div_(noise)

    def check_fn():
        pto_fn()
        torch.npu.synchronize()

        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            pto_fn()
        torch.npu.synchronize()

        worst = 0.0
        try:
            for sample_logits, sample_noise in samples:
                logits.copy_(sample_logits)
                noise.copy_(sample_noise)
                graph.replay()
                reference = cann_fn()
                worst = max(worst, max_relative_diff(pto_score, reference))
                if not torch.equal(
                    pto_score.argmax(dim=-1), reference.argmax(dim=-1)
                ):
                    return float("inf")
        finally:
            logits.copy_(first_logits)
            noise.copy_(first_noise)
            torch.npu.synchronize()

        return worst

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=TOL)
