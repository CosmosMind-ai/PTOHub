import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""FP32 sampler exponential-race capture benchmark.

PTO_SAMPLER_RACE_T and PTO_SAMPLER_RACE_V select a static shape at import.
PTO_SAMPLER_RACE_FIXTURE optionally points to a torch.save dict containing
contiguous FP32 CPU tensors: logits [T,V], temperature [T,1], noise [T,V].
Without a fixture, build creates deterministic synthetic inputs.

Both timed paths consume the same persistent noise tensor. RNG and argmax
are outside the timed region.
"""

import math
import os

import cap_bench_lib
import pypto
import torch
import torch_npu


T = int(os.environ.get("PTO_SAMPLER_RACE_T", "192"))
V = int(os.environ.get("PTO_SAMPLER_RACE_V", "129280"))
if not 24 <= T <= 192 or V < 2:
    raise ValueError("Expected 24 <= T <= 192 and V >= 2")

TILE_V = min(1280, V)
TIE_INDEX = min(TILE_V - 1, V - 2)
TOL = math.nextafter(0.02, 0.0)
FP32_TINY = torch.finfo(torch.float32).tiny


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def sampler_race_p(
    logits: pypto.Tensor((T, V), pypto.DT_FP32),
    temperature: pypto.Tensor((T, 1), pypto.DT_FP32),
    noise: pypto.Tensor((T, V), pypto.DT_FP32),
    scores: pypto.Tensor((T, V), pypto.DT_FP32),
):
    pypto.set_vec_tile_shapes(1, TILE_V)
    scaled = pypto.div(logits, temperature)
    probs = pypto.softmax(scaled, -1)
    scores[:] = pypto.div(probs, noise)


def _make_inputs():
    fixture_path = os.environ.get("PTO_SAMPLER_RACE_FIXTURE")
    if fixture_path:
        fixture = torch.load(fixture_path, map_location="cpu", weights_only=True)
        inputs = []
        for name, shape in (
            ("logits", (T, V)),
            ("temperature", (T, 1)),
            ("noise", (T, V)),
        ):
            tensor = fixture[name]
            if (
                not isinstance(tensor, torch.Tensor)
                or tensor.shape != shape
                or tensor.dtype != torch.float32
                or not tensor.is_contiguous()
            ):
                raise ValueError(f"{name}: expected contiguous FP32 {shape}")
            inputs.append(tensor.npu())
        return (*inputs, None)

    generator = torch.Generator(device="cpu").manual_seed(0)
    logits = torch.randn((T, V), dtype=torch.float32, generator=generator)
    temperature = torch.empty((T, 1), dtype=torch.float32)
    temperature.uniform_(0.7, 1.3, generator=generator)
    noise = torch.empty((T, V), dtype=torch.float32)
    noise.exponential_(1.0, generator=generator)

    logits[0].fill_(-4.0)
    logits[0, TIE_INDEX : TIE_INDEX + 2].zero_()
    temperature[0].fill_(1.0)
    noise[0].fill_(1.0)

    return logits.npu(), temperature.npu(), noise.npu(), TIE_INDEX


def build():
    torch.npu.set_device(0)
    logits, temperature, noise, expected_tie_token = _make_inputs()
    scores_pto = torch.empty_like(logits)

    def pto_fn():
        sampler_race_p(logits, temperature, noise, scores_pto)

    def cann_fn():
        scaled = torch.div(logits, temperature)
        probs = torch.softmax(scaled, dim=-1)
        return torch.div(probs, noise)

    def check_fn():
        pto_fn()
        scores_ref = cann_fn()

        tokens_pto = scores_pto.argmax(dim=-1)
        tokens_ref = scores_ref.argmax(dim=-1)
        if not torch.equal(tokens_pto, tokens_ref):
            return math.inf
        if expected_tie_token is not None and tokens_ref[0].item() != expected_tie_token:
            return math.inf

        maxdiff = 0.0
        for row_start in range(0, T, 16):
            ref = scores_ref[row_start : row_start + 16]
            got = scores_pto[row_start : row_start + 16]
            if not (torch.isfinite(ref) & torch.isfinite(got)).all().item():
                return math.inf
            relative = (got - ref).abs() / ref.abs().clamp_min(FP32_TINY)
            maxdiff = max(maxdiff, relative.amax().item())
        return maxdiff

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=TOL)
