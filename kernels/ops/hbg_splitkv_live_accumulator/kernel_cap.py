import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""Standalone SplitKV live-slot replay microbenchmark.

The synthetic producer uses the same NPU operation and contiguous output
shape on both paths. Only its destination changes: a slice of the fold slab
or a separately allocated split buffer. The reference stack runs on device.
"""

import torch
import torch_npu
import pypto

import cap_bench_lib


BATCH, HEADS, SPLITS, DV = 24, 64, 8, 512
ROWS = BATCH * HEADS
SLOT_SHAPE = (ROWS, DV)
SLAB_SHAPE = (SPLITS, ROWS, DV)
WEIGHT_SHAPE = (SPLITS, ROWS, 1)
PRODUCER_SCALE = 0.5
TOL = 0.02


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def fold_live(
    partials: pypto.Tensor(SLAB_SHAPE, pypto.DT_FP32),
    weights: pypto.Tensor(WEIGHT_SHAPE, pypto.DT_FP32),
    output: pypto.Tensor(SLOT_SHAPE, pypto.DT_FP32),
):
    pypto.set_vec_tile_shapes(8, 4, 128)
    weighted = pypto.mul(partials, weights)
    output[:] = pypto.sum(weighted, 0)


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)
    options = {"device": "npu", "dtype": torch.float32}

    source = torch.empty(SLAB_SHAPE, **options)
    logits = torch.empty(WEIGHT_SHAPE, **options)
    live_slab = torch.empty(SLAB_SHAPE, **options)
    out_pto = torch.empty(SLOT_SHAPE, **options)
    out_cann = torch.empty(SLOT_SHAPE, **options)

    source_slots = source.unbind(dim=0)
    live_slots = live_slab.unbind(dim=0)
    cann_slots = tuple(torch.empty(SLOT_SHAPE, **options) for _ in range(SPLITS))
    live_bindings = tuple(zip(source_slots, live_slots))
    cann_bindings = tuple(zip(source_slots, cann_slots))

    def emit(bindings):
        for input_slot, output_slot in bindings:
            torch.mul(input_slot, PRODUCER_SCALE, out=output_slot)

    def pto_fn():
        emit(live_bindings)
        weights = torch.softmax(logits, dim=0)
        fold_live(live_slab, weights, out_pto)

    def cann_fn():
        emit(cann_bindings)
        packed = torch.stack(cann_slots, dim=0)
        weights = torch.softmax(logits, dim=0)
        torch.sum(packed * weights, dim=0, out=out_cann)

    def stage(case_name):
        """Update persistent device inputs outside capture."""
        source.normal_()
        logits.normal_()
        if case_name == "mixed_tail":
            logits[4:, : ROWS // 2].fill_(float("-inf"))
        elif case_name == "all_empty":
            logits.fill_(float("-inf"))
            logits[0].zero_()
            source_slots[0].zero_()

    def check_fn():
        maxdiff = 0.0
        for case_name in ("full", "mixed_tail", "all_empty", "reactivate"):
            stage(case_name)
            out_pto.fill_(float("nan"))
            out_cann.fill_(float("nan"))
            pto_fn()
            cann_fn()
            diff = (out_pto - out_cann).abs()
            diff = diff.masked_fill(~torch.isfinite(diff), float("inf"))
            maxdiff = max(maxdiff, diff.amax().item())
        stage("full")
        return maxdiff

    stage("full")
    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=TOL)
