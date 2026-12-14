import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""Standalone capture smoke test for pto_mla_split_empty_tail.

The ABI is deliberately narrow: finite FP32 LSE, finite BF16 partials,
and a FP32 0/1 mask. Fully empty rows produce zero. No paged KV is read.

The torch_npu-backed reference implements the same three logical stages.
It is not a trace of the production CANN merge, and a logical stage
may lower to more than one device launch.
"""

import math

import torch
import torch_npu
import pypto

import cap_bench_lib


T, H, S, D = 24, 64, 8, 512
ROWS = T * H
MASKED_LSE = -1.0e4
TOL = math.nextafter(0.02, 0.0)


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def pto_mla_split_empty_tail(
    lse: pypto.Tensor((ROWS, S), pypto.DT_FP32),
    valid: pypto.Tensor((ROWS, S), pypto.DT_FP32),
    partial: pypto.Tensor((ROWS, S, D), pypto.DT_BF16),
    out: pypto.Tensor((ROWS, D), pypto.DT_BF16),
):
    pypto.set_vec_tile_shapes(16, S)
    penalty = pypto.mul(pypto.sub(valid, 1.0), -MASKED_LSE)
    logits = pypto.add(pypto.mul(lse, valid), penalty)
    weights = pypto.mul(pypto.softmax(logits, -1), valid)

    pypto.set_vec_tile_shapes(1, S, 128)
    weighted = pypto.mul(
        pypto.cast(partial, pypto.DT_FP32),
        pypto.reshape(weights, (ROWS, S, 1)),
    )
    merged = pypto.sum(weighted, 1)

    pypto.set_vec_tile_shapes(4, 128)
    out[:] = pypto.cast(pypto.reshape(merged, (ROWS, D)), pypto.DT_BF16)


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)

    live_count = (torch.arange(T) % (S + 1)).repeat_interleave(H)
    valid = (torch.arange(S)[None, :] < live_count[:, None]).float().npu()
    lse = (torch.randn(ROWS, S) * 4.0).clamp_(-32.0, 32.0).npu()
    partial = torch.randn(ROWS, S, D, dtype=torch.bfloat16).npu()
    out_pto = torch.empty(ROWS, D, dtype=torch.bfloat16, device=lse.device)

    def pto_fn():
        pto_mla_split_empty_tail(lse, valid, partial, out_pto)

    def cann_fn():
        logits = torch.where(valid == 1.0, lse, MASKED_LSE)
        weights = torch.softmax(logits, dim=-1) * valid
        merged = (partial.float() * weights.unsqueeze(-1)).sum(dim=1)
        return merged.to(torch.bfloat16)

    def check_fn():
        pto_fn()
        ref = cann_fn().float()
        got = out_pto.float()
        empty = ~(valid == 1.0).any(dim=1, keepdim=True)
        output_ok = (
            torch.isfinite(got).all()
            & torch.isfinite(ref).all()
            & ((~empty) | ((got == 0.0) & (ref == 0.0))).all()
        )
        if not output_ok.item():
            return math.inf

        row_error = (got - ref).abs().amax(dim=1)
        row_scale = ref.abs().amax(dim=1).clamp_min(1.0e-6)
        return (row_error / row_scale).amax().item()

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=TOL)
