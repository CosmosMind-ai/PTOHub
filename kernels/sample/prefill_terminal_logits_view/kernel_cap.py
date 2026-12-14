import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""Sweep with PTO_BATCH={2,6,24} and PTO_LENGTH={256,512}."""

import os

import torch
import torch_npu
import pypto

import cap_bench_lib


BATCH = int(os.environ.get("PTO_BATCH", "24"))
LENGTH = int(os.environ.get("PTO_LENGTH", "512"))
CASES = frozenset(
    (batch, length) for batch in (2, 6, 24) for length in (256, 512)
)
if (BATCH, LENGTH) not in CASES:
    raise ValueError("PTO_BATCH must be 2/6/24 and PTO_LENGTH must be 256/512")

TOKENS = BATCH * LENGTH
HIDDEN = 5120
VOCAB = 1024
EPS = 1e-6
TOL = 0.0078125


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def final_hidden_p(
    source: pypto.Tensor((TOKENS, HIDDEN), pypto.DT_BF16),
    gain: pypto.Tensor((HIDDEN,), pypto.DT_BF16),
    hidden: pypto.Tensor((TOKENS, HIDDEN), pypto.DT_BF16),
):
    pypto.set_vec_tile_shapes(4, 1280)
    hidden[:] = pypto.rms_norm(source, gain, epsilon=EPS)


def bind_terminal_rows(hidden, batch, length, *, exact_cohort, dense_nd):
    """Bind before capture; return None to keep the original preparation path.

    exact_cohort requires scheduler/runner host metadata: each request supplies
    exactly length consecutive physical rows and finishes prefill, and the
    original logits selection is exactly the last row of each block in order.
    dense_nd comes from the producer's format contract, not stride alone.
    """
    if not exact_cohort or not dense_nd or (batch, length) not in CASES:
        return None
    if (
        hidden.device.type != "npu"
        or tuple(hidden.shape) != (batch * length, HIDDEN)
        or hidden.stride() != (HIDDEN, 1)
    ):
        return None

    rows = hidden.view(batch, length, HIDDEN)[:, length - 1, :]
    expected_ptr = (
        hidden.data_ptr() + (length - 1) * HIDDEN * hidden.element_size()
    )
    if rows.stride() != (length * HIDDEN, 1) or rows.data_ptr() != expected_ptr:
        return None
    return rows


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)

    source = torch.randn(TOKENS, HIDDEN, dtype=torch.bfloat16).npu()
    gain = torch.ones(HIDDEN, dtype=torch.bfloat16).npu()
    hidden = torch.empty_like(source)
    final_hidden_p(source, gain, hidden)
    torch.npu.synchronize()

    weight = (
        torch.randn(HIDDEN, VOCAB, dtype=torch.float32)
        .mul_(0.25 / HIDDEN**0.5)
        .to(torch.bfloat16)
        .npu()
    )
    indices = (
        torch.arange(BATCH, dtype=torch.int64).add_(1).mul_(LENGTH).sub_(1).npu()
    )
    packed = hidden.new_empty((BATCH, HIDDEN))
    output_pto = hidden.new_empty((BATCH, VOCAB))
    output_cann = hidden.new_empty((BATCH, VOCAB))

    rows = bind_terminal_rows(
        hidden, BATCH, LENGTH, exact_cohort=True, dense_nd=True
    )

    def packed_project(output):
        torch.index_select(hidden, 0, indices, out=packed)
        torch.mm(packed, weight, out=output)

    def pto_fn():
        if rows is None:
            packed_project(output_pto)
        else:
            torch.mm(rows, weight, out=output_pto)

    def cann_fn():
        packed_project(output_cann)

    def check_fn():
        pto_fn()
        cann_fn()
        error = (output_pto.float() - output_cann.float()).abs()
        maxdiff = torch.where(
            torch.isfinite(error), error, float("inf")
        ).amax().item()
        return maxdiff if rows is not None else float("inf")

    return pto_fn, cann_fn, check_fn


def main():
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=TOL)


if __name__ == "__main__":
    main()
