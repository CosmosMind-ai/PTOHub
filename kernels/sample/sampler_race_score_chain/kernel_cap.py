import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""Capture benchmark for FP32 temperature scaling, softmax, and noise division.

Run one static shape per process:
    SAMPLER_RACE_T=192 python kernel_cap.py

Optional SAMPLER_RACE_FIXTURE points to a torch.save file containing
{"cases": [case, ...]}. Each case contains contiguous CPU tensors:
    logits:      float32 [T, 129280], before temperature scaling
    temperature: float32 [T, 1], effective divisor in the baseline
    noise:       float32 [T, 129280], actual baseline exponential draws
    scores:      float32 [T, 129280], after noise division, before argmax
    tokens:      int64 [T], baseline argmax

The first case is timed; all supplied cases are checked. RNG and argmax
are outside both timed closures. Synthetic inputs exercise the arithmetic
and capture path, not production dispatch.
"""

import math
import os

import cap_bench_lib
import pypto
import torch
import torch_npu


VOCAB = 129280
TOL = math.nextafter(0.02, 0.0)
FP32_TINY = torch.finfo(torch.float32).tiny


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def race_6(
    logits: pypto.Tensor((6, VOCAB), pypto.DT_FP32),
    temperature: pypto.Tensor((6, 1), pypto.DT_FP32),
    noise: pypto.Tensor((6, VOCAB), pypto.DT_FP32),
    scores: pypto.Tensor((6, VOCAB), pypto.DT_FP32),
):
    pypto.set_vec_tile_shapes(1, 1280)
    scaled = pypto.div(logits, temperature)
    probs = pypto.softmax(scaled, -1)
    scores[:] = pypto.div(probs, noise)


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def race_24(
    logits: pypto.Tensor((24, VOCAB), pypto.DT_FP32),
    temperature: pypto.Tensor((24, 1), pypto.DT_FP32),
    noise: pypto.Tensor((24, VOCAB), pypto.DT_FP32),
    scores: pypto.Tensor((24, VOCAB), pypto.DT_FP32),
):
    pypto.set_vec_tile_shapes(1, 1280)
    scaled = pypto.div(logits, temperature)
    probs = pypto.softmax(scaled, -1)
    scores[:] = pypto.div(probs, noise)


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def race_96(
    logits: pypto.Tensor((96, VOCAB), pypto.DT_FP32),
    temperature: pypto.Tensor((96, 1), pypto.DT_FP32),
    noise: pypto.Tensor((96, VOCAB), pypto.DT_FP32),
    scores: pypto.Tensor((96, VOCAB), pypto.DT_FP32),
):
    pypto.set_vec_tile_shapes(1, 1280)
    scaled = pypto.div(logits, temperature)
    probs = pypto.softmax(scaled, -1)
    scores[:] = pypto.div(probs, noise)


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def race_192(
    logits: pypto.Tensor((192, VOCAB), pypto.DT_FP32),
    temperature: pypto.Tensor((192, 1), pypto.DT_FP32),
    noise: pypto.Tensor((192, VOCAB), pypto.DT_FP32),
    scores: pypto.Tensor((192, VOCAB), pypto.DT_FP32),
):
    pypto.set_vec_tile_shapes(1, 1280)
    scaled = pypto.div(logits, temperature)
    probs = pypto.softmax(scaled, -1)
    scores[:] = pypto.div(probs, noise)


KERNELS = {6: race_6, 24: race_24, 96: race_96, 192: race_192}
INPUT_NAMES = ("logits", "temperature", "noise")


def synthetic_case(rows):
    generator = torch.Generator(device="cpu").manual_seed(0)
    options = {"device": "cpu", "dtype": torch.float32}
    return {
        "logits": torch.empty((rows, VOCAB), **options).uniform_(
            -2.0, 2.0, generator=generator
        ),
        "temperature": torch.empty((rows, 1), **options).uniform_(
            0.7, 1.3, generator=generator
        ),
        "noise": torch.empty((rows, VOCAB), **options).exponential_(
            1.0, generator=generator
        ),
    }


def load_cases(rows):
    path = os.environ.get("SAMPLER_RACE_FIXTURE")
    if not path:
        return [synthetic_case(rows)]

    cases = torch.load(path, map_location="cpu", weights_only=True)["cases"]
    if not isinstance(cases, (list, tuple)) or not cases:
        raise ValueError("fixture must contain at least one case")

    specs = {
        "logits": ((rows, VOCAB), torch.float32),
        "temperature": ((rows, 1), torch.float32),
        "noise": ((rows, VOCAB), torch.float32),
        "scores": ((rows, VOCAB), torch.float32),
        "tokens": ((rows,), torch.int64),
    }
    for index, case in enumerate(cases):
        for name, (shape, dtype) in specs.items():
            tensor = case[name]
            if (
                not isinstance(tensor, torch.Tensor)
                or tensor.device.type != "cpu"
                or tensor.shape != shape
                or tensor.dtype != dtype
                or not tensor.is_contiguous()
            ):
                raise ValueError(f"case {index}: {name} must be contiguous {dtype} {shape}")
    return cases


def device_inputs(case):
    return tuple(case[name].npu() for name in INPUT_NAMES)


def cann_scores(logits, temperature, noise):
    scaled = torch.div(logits, temperature)
    probs = torch.softmax(scaled, dim=-1, dtype=torch.float32)
    return torch.div(probs, noise)


def max_relative_diff(candidate, reference):
    error = (candidate - reference).abs() / reference.abs().clamp_min(FP32_TINY)
    value = error.amax().item()
    return value if math.isfinite(value) else math.inf


def check_case(candidate, reference, case):
    candidate_tokens = candidate.argmax(dim=-1)
    reference_tokens = reference.argmax(dim=-1)
    if not (candidate_tokens == reference_tokens).all().item():
        return math.inf

    maxdiff = max_relative_diff(candidate, reference)
    if "scores" in case:
        expected_tokens = case["tokens"].npu()
        if not (reference_tokens == expected_tokens).all().item():
            return math.inf
        maxdiff = max(
            maxdiff,
            max_relative_diff(candidate, case["scores"].npu()),
        )
    return maxdiff


def build():
    rows = int(os.environ.get("SAMPLER_RACE_T", "192"))
    if rows not in KERNELS:
        raise ValueError("SAMPLER_RACE_T must be one of 6, 24, 96, 192")

    torch.npu.set_device(0)
    cases = load_cases(rows)
    kernel = KERNELS[rows]
    timed_inputs = device_inputs(cases[0])
    timed_output = torch.empty_like(timed_inputs[0])

    def pto_fn():
        kernel(*timed_inputs, timed_output)

    def cann_fn():
        cann_scores(*timed_inputs)

    def check_fn():
        pto_fn()
        maxdiff = check_case(timed_output, cann_scores(*timed_inputs), cases[0])
        for index in range(1, len(cases)):
            case = cases[index]
            inputs = device_inputs(case)
            output = torch.empty_like(inputs[0])
            kernel(*inputs, output)
            maxdiff = max(maxdiff, check_case(output, cann_scores(*inputs), case))
        return maxdiff

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=TOL)
