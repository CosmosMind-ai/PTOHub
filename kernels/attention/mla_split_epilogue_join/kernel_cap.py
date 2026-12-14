import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""FULL_DECODE_ONLY MLA split epilogue, one static graph per (T, S).

Select a bucket before import: MLA_T=96 MLA_SPLITS=8 python kernel_cap.py

The standalone run uses a CANN-backed ATen reference and a BF16 fixture
projection. It is a capture/numerics screen, not a production W4A8 result.
For a production run, call build() with the real partial buffers, the unchanged
projection chain, and the production CANN partial-to-residual entry point.
Compare that replay with both the CANN chain and the winning PTO root chain
over the same endpoints. Require >=20 us savings vs CANN and no regression vs
the root chain. The standalone CAP_BENCH line does not establish either gate.

Input ABI: split_lse contains natural-log LSEs; partial contains locally
normalized values. An unused split has LSE=-inf and a zero value vector.
An entirely empty row has zero values in every split and a finite LSE of zero
in split 0, so softmax is defined; empty marks that row for LSE=-inf on export.
These are producer-write contracts. If production needs repacking or
neutralization to satisfy them, include that work in the measured graph.
"""

import os

import torch
import torch_npu
import pypto

import cap_bench_lib


TOKENS = int(os.environ.get("MLA_T", "192"))
SPLITS = int(os.environ.get("MLA_SPLITS", "8"))
if TOKENS not in (6, 24, 96, 192) or SPLITS not in (4, 8):
    raise ValueError("MLA_T must be 6/24/96/192 and MLA_SPLITS must be 4/8")

HEADS = 64
LATENT = 512
HIDDEN = 5120
ROWS = TOKENS * HEADS
FIXTURE_VALUE_DIM = 128
TOL = 0.02


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def merge_lse_p(
    partial: pypto.Tensor((ROWS, SPLITS, LATENT), pypto.DT_BF16),
    split_lse: pypto.Tensor((ROWS, SPLITS), pypto.DT_FP32),
    merged_out: pypto.Tensor((ROWS, LATENT), pypto.DT_BF16),
    lse_out: pypto.Tensor((ROWS, 1), pypto.DT_FP32),
):
    pypto.set_vec_tile_shapes(32, SPLITS)
    prob = pypto.softmax(split_lse, -1)
    max_prob = pypto.amax(prob, -1, True)
    max_lse = pypto.amax(split_lse, -1, True)

    pypto.set_vec_tile_shapes(32, 1)
    quarter_power = pypto.rsqrt(pypto.rsqrt(max_prob))
    numerator = pypto.add(pypto.mul(quarter_power, -1.0), 1.0)
    ratio = pypto.div(numerator, pypto.add(quarter_power, 1.0))
    ratio_sq = pypto.mul(ratio, ratio)
    series = pypto.add(pypto.mul(ratio_sq, 1.0 / 9.0), 1.0 / 7.0)
    series = pypto.add(pypto.mul(ratio_sq, series), 1.0 / 5.0)
    series = pypto.add(pypto.mul(ratio_sq, series), 1.0 / 3.0)
    series = pypto.add(pypto.mul(ratio_sq, series), 1.0)
    correction = pypto.mul(pypto.mul(ratio, series), 8.0)
    lse_out[:] = pypto.add(max_lse, correction)

    pypto.set_vec_tile_shapes(SPLITS, LATENT)
    partial_2d = pypto.reshape(partial, (ROWS * SPLITS, LATENT))
    prob_2d = pypto.reshape(prob, (ROWS * SPLITS, 1))
    weighted_2d = pypto.mul(pypto.cast(partial_2d, pypto.DT_FP32), prob_2d)

    pypto.set_vec_tile_shapes(1, SPLITS, LATENT)
    weighted = pypto.reshape(weighted_2d, (ROWS, SPLITS, LATENT))
    merged = pypto.sum(weighted, 1, False)

    pypto.set_vec_tile_shapes(4, LATENT)
    merged_out[:] = pypto.cast(merged, pypto.DT_BF16)


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def residual_p(
    delta: pypto.Tensor((TOKENS, HIDDEN), pypto.DT_BF16),
    residual: pypto.Tensor((TOKENS, HIDDEN), pypto.DT_BF16),
    output: pypto.Tensor((TOKENS, HIDDEN), pypto.DT_BF16),
):
    pypto.set_vec_tile_shapes(4, 640)
    delta_f32 = pypto.cast(delta, pypto.DT_FP32)
    residual_f32 = pypto.cast(residual, pypto.DT_FP32)
    output[:] = pypto.cast(pypto.add(delta_f32, residual_f32), pypto.DT_BF16)


def _fixture_inputs():
    torch.npu.set_device(0)
    torch.manual_seed(0)
    device = torch.device("npu:0")

    partial = (
        torch.randn(ROWS, SPLITS, LATENT, device=device, dtype=torch.bfloat16)
        * 0.25
    )
    split_lse = torch.randn(ROWS, SPLITS, device=device, dtype=torch.float32) * 8
    residual = (
        torch.randn(TOKENS, HIDDEN, device=device, dtype=torch.bfloat16) * 0.25
    )

    split_lse[1::11].zero_()
    split_lse[2::11, 1:].fill_(-torch.inf)
    partial[2::11, 1:].zero_()
    split_lse[3::11, 1::2].fill_(-torch.inf)
    partial[3::11, 1::2].zero_()

    empty = torch.zeros((ROWS, 1), device=device, dtype=torch.bool)
    empty[::19].fill_(True)
    partial[::19].zero_()
    split_lse[::19].fill_(-torch.inf)
    split_lse[::19, 0].zero_()
    return partial, split_lse, empty, residual


def _fixture_projection(device):
    """A real head-to-hidden shape change, not a production W4A8 substitute."""
    value_weight = torch.randn(
        HEADS, LATENT, FIXTURE_VALUE_DIM, device=device, dtype=torch.bfloat16
    ) * (LATENT ** -0.5)
    output_weight = torch.randn(
        HEADS * FIXTURE_VALUE_DIM,
        HIDDEN,
        device=device,
        dtype=torch.bfloat16,
    ) * ((HEADS * FIXTURE_VALUE_DIM) ** -0.5)
    per_head = torch.empty(
        (HEADS, TOKENS, FIXTURE_VALUE_DIM), device=device, dtype=torch.bfloat16
    )
    packed = torch.empty(
        (TOKENS, HEADS, FIXTURE_VALUE_DIM), device=device, dtype=torch.bfloat16
    )
    packed_2d = packed.view(TOKENS, HEADS * FIXTURE_VALUE_DIM)
    per_token = per_head.transpose(0, 1)

    def project_into(merged, delta_out):
        head_input = merged.view(TOKENS, HEADS, LATENT).transpose(0, 1)
        torch.bmm(head_input, value_weight, out=per_head)
        packed.copy_(per_token)
        torch.mm(packed_2d, output_weight, out=delta_out)

    return project_into


def _fixture_cann_segment(device, project_into):
    prob = torch.empty((ROWS, SPLITS), device=device, dtype=torch.float32)
    prob_3d = prob.view(ROWS, SPLITS, 1)
    weighted = torch.empty(
        (ROWS, SPLITS, LATENT), device=device, dtype=torch.float32
    )
    merged_f32 = torch.empty((ROWS, LATENT), device=device, dtype=torch.float32)
    merged = torch.empty((ROWS, LATENT), device=device, dtype=torch.bfloat16)
    delta = torch.empty((TOKENS, HIDDEN), device=device, dtype=torch.bfloat16)

    def cann_segment_into(partial, split_lse, empty, residual, lse_out, output):
        torch.softmax(split_lse, dim=-1, out=prob)
        torch.mul(partial, prob_3d, out=weighted)
        torch.sum(weighted, dim=1, out=merged_f32)
        merged.copy_(merged_f32)
        torch.logsumexp(split_lse, dim=-1, keepdim=True, out=lse_out)
        lse_out.masked_fill_(empty, -torch.inf)
        project_into(merged, delta)
        torch.add(delta, residual, out=output)

    return cann_segment_into


def build(*, inputs=None, project_into=None, cann_segment_into=None):
    """Return the three zero-argument capture-benchmark closures.

    Production adapters must write their supplied destinations directly and
    bind persistent scratch before capture. project_into(merged, delta_out)
    preserves the real value/output projections, W4A8 quantization, TP edges,
    and rounding through the existing BF16 residual-add boundary. The CANN
    adapter takes (partial, split_lse, empty, residual, lse_out, output) and
    runs the original chain through the same two output boundaries.
    """
    if inputs is None:
        if project_into is not None or cann_segment_into is not None:
            raise ValueError("Production adapters require production inputs")
        inputs = _fixture_inputs()
        project_into = _fixture_projection(inputs[0].device)
        cann_segment_into = _fixture_cann_segment(inputs[0].device, project_into)
    elif project_into is None or cann_segment_into is None:
        raise ValueError("Production inputs require both production adapters")

    partial, split_lse, empty, residual = inputs
    device = partial.device
    merged_pto = torch.empty((ROWS, LATENT), device=device, dtype=torch.bfloat16)
    delta_pto = torch.empty_like(residual)
    output_pto = torch.empty_like(residual)
    output_ref = torch.empty_like(residual)
    lse_pto = torch.empty_like(split_lse[:, :1], memory_format=torch.contiguous_format)
    lse_ref = torch.empty_like(lse_pto)

    def pto_fn():
        merge_lse_p(partial, split_lse, merged_pto, lse_pto)
        lse_pto.masked_fill_(empty, -torch.inf)
        project_into(merged_pto, delta_pto)
        residual_p(delta_pto, residual, output_pto)

    def cann_fn():
        cann_segment_into(partial, split_lse, empty, residual, lse_ref, output_ref)

    def check_fn():
        pto_fn()
        cann_fn()
        residual_diff = (output_pto.float() - output_ref.float()).abs().amax()
        both_empty_lse = torch.isneginf(lse_pto) & torch.isneginf(lse_ref) & empty
        lse_diff = torch.where(
            both_empty_lse, 0.0, (lse_pto - lse_ref).abs()
        ).amax()
        maxdiff = torch.maximum(residual_diff, lse_diff)
        return torch.nan_to_num(maxdiff, nan=float("inf"), posinf=float("inf")).item()

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=TOL)
