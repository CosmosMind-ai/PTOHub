import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""Fixed-row padding isolation benchmark for RMSNorm + BF16 residual.

Run one static bucket per process: STEP_CAPACITY=24, 96, or 192.
The output uses physical row order. Only rows below the device-resident
length are live. The replica ends at the handoff to a downstream consumer;
it does not model a gather, cross-row operator, or whole-model latency.
"""

import math
import os

import torch
import torch_npu
import pypto

import cap_bench_lib


ACTIVE_BY_CAPACITY = {24: 6, 96: 24, 192: 96}
CAPACITY = int(os.environ.get("STEP_CAPACITY", "192"))
if CAPACITY not in ACTIVE_BY_CAPACITY:
    raise ValueError("STEP_CAPACITY must be 24, 96, or 192")

ACTIVE = ACTIVE_BY_CAPACITY[CAPACITY]
HIDDEN = 5120
EPS = 1e-6
TOL = 0.03125


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def rms_rows(
    hidden: pypto.Tensor((CAPACITY, HIDDEN), pypto.DT_BF16),
    weight: pypto.Tensor((HIDDEN,), pypto.DT_BF16),
    output: pypto.Tensor((CAPACITY, HIDDEN), pypto.DT_BF16),
):
    pypto.set_vec_tile_shapes(4, 1280)
    output[:] = pypto.rms_norm(hidden, weight, epsilon=EPS)


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)
    device = torch.device("npu:0")
    dtype = torch.bfloat16
    shape = (CAPACITY, HIDDEN)

    hidden = torch.empty(shape, dtype=dtype, device=device)
    skip = torch.empty_like(hidden)
    weight = torch.linspace(0.5, 1.0, HIDDEN, dtype=torch.float32).to(
        device=device, dtype=dtype
    )

    positions = torch.arange(CAPACITY, dtype=torch.int32, device=device)
    length = torch.empty((1,), dtype=torch.int32, device=device)
    zero = torch.zeros((), dtype=dtype, device=device)

    pto_invalid = torch.empty(CAPACITY, dtype=torch.bool, device=device)
    cann_invalid = torch.empty_like(pto_invalid)
    pto_invalid_col = pto_invalid.view(CAPACITY, 1)
    cann_invalid_col = cann_invalid.view(CAPACITY, 1)

    pto_norm = torch.empty_like(hidden)
    pto_rows = torch.empty_like(hidden)
    pto_out = torch.empty_like(hidden)
    cann_ingress = torch.empty_like(hidden)
    cann_out = torch.empty_like(hidden)

    def pto_fn():
        rms_rows(hidden, weight, pto_norm)
        torch.add(pto_norm, skip, out=pto_rows)
        torch.ge(positions, length, out=pto_invalid)
        torch.where(pto_invalid_col, zero, pto_rows, out=pto_out)

    def cann_fn():
        torch.ge(positions, length, out=cann_invalid)
        torch.where(cann_invalid_col, zero, hidden, out=cann_ingress)
        normalized, _ = torch_npu.npu_rms_norm(
            cann_ingress, weight, epsilon=EPS
        )
        torch.add(normalized, skip, out=cann_out)
        cann_out.masked_fill_(cann_invalid_col, 0)

    def load_step(count, generation, poison_tail):
        length.fill_(count)
        hidden[:count].normal_()
        skip[:count].normal_(mean=0.125 * generation, std=0.5)
        if poison_tail and count < CAPACITY:
            hidden[count:].fill_(float("nan"))
            skip[count::2].fill_(float("inf"))
            skip[count + 1::2].fill_(-8192.0)

    def check_fn():
        load_step(ACTIVE, 0, poison_tail=True)
        pto_fn()
        cann_fn()
        torch.npu.synchronize()

        pto_graph = torch.npu.NPUGraph()
        cann_graph = torch.npu.NPUGraph()
        with torch.npu.graph(pto_graph):
            pto_fn()
        with torch.npu.graph(cann_graph):
            cann_fn()

        short = max(1, ACTIVE // 2)
        cases = (
            (ACTIVE, True),
            (CAPACITY, False),
            (short, False),
            (0, True),
            (ACTIVE, True),
        )
        worst = 0.0
        for generation, (count, poison_tail) in enumerate(cases, 1):
            load_step(count, generation, poison_tail)
            pto_out.fill_(float("nan"))
            cann_out.fill_(float("nan"))
            pto_graph.replay()
            cann_graph.replay()

            if count:
                normalized, _ = torch_npu.npu_rms_norm(
                    hidden[:count], weight, epsilon=EPS
                )
                expected = (normalized + skip[:count]).float()
                pto_live = pto_out[:count].float()
                cann_live = cann_out[:count].float()
                error = torch.stack(
                    (
                        (pto_live - cann_live).abs().amax(),
                        (pto_live - expected).abs().amax(),
                        (cann_live - expected).abs().amax(),
                    )
                ).amax().item()
                worst = max(worst, error) if math.isfinite(error) else math.inf

            if count < CAPACITY:
                tail_is_zero = (
                    (pto_out[count:] == 0).all()
                    & (cann_out[count:] == 0).all()
                )
                if not tail_is_zero.item():
                    worst = math.inf

        load_step(ACTIVE, 0, poison_tail=True)
        torch.npu.synchronize()
        return worst

    load_step(ACTIVE, 0, poison_tail=True)
    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=TOL)
