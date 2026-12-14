import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""Self-contained MLA split-merge smoke bench; not a production benchmark.

Run one static specialization per process:
    MLA_T=24 MLA_S=4 python kernel_cap.py

MLA_T: 24 or 96. MLA_S: 4 or 8. H=64, D=512.
Inputs are contiguous: FP32 LSE, FP32 0/1 validity, finite BF16 partial O.
The synthetic LSE domain is [-80, 80]. The finite mask bias is valid for
this domain; this benchmark does not establish a production LSE contract.
No page tables, serving hook, or decode integration.
"""

import os

import torch
import torch_npu
import pypto

import cap_bench_lib


TOKENS = int(os.environ.get("MLA_T", "24"))
SPLITS = int(os.environ.get("MLA_S", "4"))
if TOKENS not in (24, 96) or SPLITS not in (4, 8):
    raise ValueError("MLA_T must be 24 or 96; MLA_S must be 4 or 8")

HEADS = 64
ROWS = TOKENS * HEADS
VALUE_DIM = 512
MASK_BIAS = 10000.0
TOL = 0.02


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def merge_p(
    lse: pypto.Tensor((ROWS, SPLITS), pypto.DT_FP32),
    valid: pypto.Tensor((ROWS, SPLITS), pypto.DT_FP32),
    partial: pypto.Tensor((ROWS, SPLITS, VALUE_DIM), pypto.DT_BF16),
    out: pypto.Tensor((ROWS, VALUE_DIM), pypto.DT_BF16),
):
    pypto.set_vec_tile_shapes(16, SPLITS)
    bias = pypto.sub(pypto.mul(valid, MASK_BIAS), MASK_BIAS)
    logits = pypto.add(lse, bias)
    weights = pypto.mul(pypto.softmax(logits, -1), valid)
    weights_3d = pypto.reshape(weights, [ROWS, SPLITS, 1])

    pypto.set_vec_tile_shapes(4, SPLITS, 128)
    weighted = pypto.mul(pypto.cast(partial, pypto.DT_FP32), weights_3d)
    merged = pypto.sum(weighted, 1, False)

    pypto.set_vec_tile_shapes(4, 128)
    out[:] = pypto.cast(merged, pypto.DT_BF16)


def build():
    torch.npu.set_device(0)
    generator = torch.Generator(device="cpu").manual_seed(0)

    lse_host = torch.empty((ROWS, SPLITS), dtype=torch.float32)
    lse_host.uniform_(-80.0, 80.0, generator=generator)
    lse_host[3::8].mul_(0.001)

    valid_host = torch.randint(
        0, 2, (ROWS, SPLITS), generator=generator, dtype=torch.int32
    ).to(torch.float32)
    valid_host[:, 0] = 1.0
    valid_host[0::8] = 0.0
    valid_host[1::8] = 0.0
    valid_host[1::8, -1] = 1.0
    valid_host[2::8] = 1.0
    valid_host[3::8] = 1.0

    partial_host = torch.randn(
        (ROWS, SPLITS, VALUE_DIM), generator=generator, dtype=torch.float32
    ).to(torch.bfloat16)

    lse = lse_host.npu()
    valid = valid_host.npu()
    partial = partial_host.npu()
    candidate = torch.empty(
        (ROWS, VALUE_DIM), dtype=torch.bfloat16, device=partial.device
    )

    def pto_fn():
        merge_p(lse, valid, partial, candidate)

    def reference_chain():
        inactive = valid == 0
        empty = inactive.all(dim=1, keepdim=True)
        logits = lse.masked_fill(inactive, float("-inf"))
        logits = logits.masked_fill(empty, 0.0)
        weights = torch.softmax(logits, dim=1).masked_fill(inactive, 0.0)
        weighted = partial.float() * weights.unsqueeze(-1)
        return weighted.sum(dim=1).to(torch.bfloat16)

    def cann_fn():
        reference_chain()

    def check_fn():
        candidate.fill_(float("nan"))
        pto_fn()
        reference = reference_chain()

        actual = candidate.float()
        expected = reference.float()
        row_error = (actual - expected).abs().amax(dim=1)
        row_scale = expected.abs().amax(dim=1).clamp_min(1e-6)
        max_relative_error = (row_error / row_scale).amax()

        empty_error = torch.maximum(
            actual[0::8].abs().amax(), expected[0::8].abs().amax()
        )
        finite = torch.isfinite(actual).all() & torch.isfinite(expected).all()

        torch.npu.synchronize()
        if not finite.item() or empty_error.item() != 0.0:
            return float("inf")
        return float(max_relative_error.item())

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    print(
        f"MLA_SMOKE_ONLY T={TOKENS} H={HEADS} S={SPLITS} "
        "baseline=synthetic_npu_reference production_eligible=0",
        flush=True,
    )
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=TOL)
