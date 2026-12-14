import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""kernel_cap.py：32 个请求，每请求 6 行，40 层共享本步的稠密行谓词。"""

import math

import torch
import torch_npu
import pypto

import cap_bench_lib


REQUESTS = 32
LANES = 6
LAYERS = 40
TOL = 1e-6


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def emit_row_predicate(
    lengths: pypto.Tensor((REQUESTS, 1), pypto.DT_INT32),
    lane_ids: pypto.Tensor((REQUESTS, LANES), pypto.DT_FP32),
    output: pypto.Tensor((REQUESTS, LANES), pypto.DT_FP32),
):
    pypto.set_vec_tile_shapes(REQUESTS, LANES)
    count = pypto.cast(lengths, pypto.DT_FP32)
    distance = pypto.sub(count, lane_ids)
    previous = pypto.sub(distance, 1.0)
    slope = pypto.sub(pypto.abs(distance), pypto.abs(previous))
    output[:] = pypto.mul(pypto.add(slope, 1.0), 0.5)


def build():
    torch.npu.set_device(0)
    device = torch.device("npu:0")

    request_ids = torch.arange(REQUESTS, dtype=torch.int32, device=device)
    initial = request_ids.remainder(LANES + 1).reshape(REQUESTS, 1)
    lengths = initial.clone()

    lane_ids = torch.arange(LANES, dtype=torch.int32, device=device)
    lane_ids = lane_ids.view(1, LANES).expand(REQUESTS, LANES)
    lane_ids_fp32 = lane_ids.to(torch.float32).contiguous()

    shared = torch.empty((REQUESTS, LANES), dtype=torch.float32, device=device)
    per_layer = tuple(torch.empty_like(shared) for _ in range(LAYERS))

    def pto_fn():
        emit_row_predicate(lengths, lane_ids_fp32, shared)

    def cann_fn():
        expanded_lengths = lengths.expand_as(lane_ids)
        for destination in per_layer:
            torch.lt(lane_ids, expanded_lengths, out=destination)

    def check_fn():
        worst = 0.0
        try:
            for counts in (
                initial,
                LANES - initial,
                torch.zeros_like(initial),
                torch.full_like(initial, LANES),
            ):
                lengths.copy_(counts)
                shared.fill_(-2.0)
                for destination in per_layer:
                    destination.fill_(-3.0)

                pto_fn()
                cann_fn()

                expected = (lane_ids < counts).float()
                errors = [(shared - expected).abs().amax()]
                errors.extend((shared - dest).abs().amax() for dest in per_layer)
                error = torch.stack(errors).amax().item()
                if not math.isfinite(error):
                    return float("inf")
                worst = max(worst, error)
        finally:
            lengths.copy_(initial)
        return worst

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=TOL)
