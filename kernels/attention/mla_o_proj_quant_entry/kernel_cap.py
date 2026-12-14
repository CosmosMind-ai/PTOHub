import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""Self-contained capture microbenchmark for the MLA o_proj quant entry."""

import math
import os

import torch
import torch_npu
import pypto

import cap_bench_lib


CAPTURE_SIZES = (6, 24, 96, 192)
T = int(os.environ.get("MLA_T", "192"))
if T not in CAPTURE_SIZES:
    raise ValueError(f"MLA_T must be one of {CAPTURE_SIZES}, got {T}")

HEADS = 64
HEAD_WIDTH = 128
WIDTH = HEADS * HEAD_WIDTH
GUARD_WIDTH = 32
PEAK_FLOOR = 2.0 ** -121
TOL = 0.02


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def mla_o_proj_quant_entry(
    src: pypto.Tensor((HEADS * T, HEAD_WIDTH), pypto.DT_FP32),
    row_ids: pypto.Tensor((T * HEADS,), pypto.DT_INT32),
    guard_keep: pypto.Tensor((T, GUARD_WIDTH), pypto.DT_FP32),
    guard_floor: pypto.Tensor((T, GUARD_WIDTH), pypto.DT_FP32),
    codes_out: pypto.Tensor((T, WIDTH), pypto.DT_INT8),
    scales_out: pypto.Tensor((T, 1), pypto.DT_FP32),
):
    pypto.set_vec_tile_shapes(1, 1024)
    gathered = pypto.index_select(src, 0, row_ids)
    packed = pypto.reshape(gathered, [T, WIDTH])
    bf16_values = pypto.cast(packed, pypto.DT_BF16)
    values = pypto.cast(bf16_values, pypto.DT_FP32)

    peak = pypto.reshape(pypto.amax(pypto.abs(values), -1), [T, 1])
    guard_candidates = pypto.add(pypto.mul(peak, guard_keep), guard_floor)
    safe_peak = pypto.reshape(pypto.amax(guard_candidates, -1), [T, 1])
    multiplier = pypto.mul(pypto.reciprocal(safe_peak), 127.0)

    codes_out[:] = pypto.quantize(values, multiplier, pypto.DT_INT8, axis=-1)
    scales_out[:] = pypto.div(peak, 127.0)


def make_case(seed):
    """Finite head-major input with padding and rounding probes."""
    generator = torch.Generator().manual_seed(seed)
    case = torch.randn(
        HEADS, T, HEAD_WIDTH, generator=generator, dtype=torch.float32
    )
    case[:, 0, :].zero_()
    case[:, 1, :].zero_()
    case[0, 1, :10] = torch.tensor(
        [127.0, -127.0, 0.5, 1.5, 2.5, -0.5, -1.5, -2.5, 0.501, -0.501],
        dtype=torch.float32,
    )
    case[:, 2, :].mul_(0.125)
    return case.view(HEADS * T, HEAD_WIDTH)


def build():
    torch.npu.set_device(0)
    device = torch.device("npu:0")

    cases = tuple(make_case(seed).to(device) for seed in (7, 53))
    src = cases[0].clone()
    codes_pto = torch.empty((T, WIDTH), dtype=torch.int8, device=device)
    scales_pto = torch.empty((T, 1), dtype=torch.float32, device=device)

    token_ids = torch.arange(T, dtype=torch.int32)
    head_ids = torch.arange(HEADS, dtype=torch.int32)
    row_ids = (head_ids[None, :] * T + token_ids[:, None]).reshape(-1).to(device)

    guard_keep_host = torch.zeros((T, GUARD_WIDTH), dtype=torch.float32)
    guard_floor_host = torch.zeros_like(guard_keep_host)
    guard_keep_host[:, 0] = 1.0
    guard_floor_host[:, 1] = PEAK_FLOOR
    guard_keep = guard_keep_host.to(device)
    guard_floor = guard_floor_host.to(device)

    def pto_fn():
        mla_o_proj_quant_entry(
            src, row_ids, guard_keep, guard_floor, codes_pto, scales_pto
        )

    def cann_fn():
        packed = (
            src.view(HEADS, T, HEAD_WIDTH)
            .transpose(0, 1)
            .contiguous()
            .view(T, WIDTH)
        )
        bf16_values = packed.to(torch.bfloat16)
        values = bf16_values.float()
        peak = values.abs().amax(dim=-1, keepdim=True)
        multiplier = peak.clamp_min(PEAK_FLOOR).reciprocal() * 127.0
        codes = (values * multiplier).round().clamp(-127, 127).to(torch.int8)
        scales = peak / 127.0
        return codes, scales

    def check_fn():
        worst_scale_error = 0.0
        for case in cases:
            src.copy_(case)
            pto_fn()
            codes_ref, scales_ref = cann_fn()
            torch.npu.synchronize()

            if bool((codes_pto != codes_ref).any().item()):
                return math.inf
            if bool(((scales_ref == 0) & (scales_pto != 0)).any().item()):
                return math.inf

            denominator = scales_ref.abs().clamp_min(torch.finfo(torch.float32).tiny)
            scale_error = (
                (scales_pto - scales_ref).abs() / denominator
            ).amax().item()
            if not math.isfinite(scale_error):
                return math.inf
            worst_scale_error = max(worst_scale_error, scale_error)
        return worst_scale_error

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(
        pto_fn, cann_fn, maxdiff, tol=math.nextafter(TOL, 0.0)
    )
