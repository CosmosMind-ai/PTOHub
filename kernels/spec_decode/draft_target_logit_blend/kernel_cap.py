import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""draft_target_logit_blend: dense positive residual and per-row local mass."""

import math
import os

import torch
import torch_npu
import pypto

import cap_bench_lib


BATCH = 24
POSITIONS = 4
ROWS = BATCH * POSITIONS
V_LOCAL = int(os.environ.get("V_LOCAL", "129280"))
TOL = 1e-6

if V_LOCAL <= 0 or V_LOCAL % 8 != 0:
    raise ValueError("V_LOCAL must be positive and divisible by 8 for FP32 rows")

PROB_SHAPE = (BATCH, POSITIONS, V_LOCAL)
MASS_SHAPE = (BATCH, POSITIONS)
ROW_SHAPE = (ROWS, V_LOCAL)
MASS_COLUMN = (ROWS, 1)

TILE_V = next(
    width
    for width in range(min(1024, V_LOCAL), 0, -8)
    if V_LOCAL % width == 0
)


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def blend_p(
    target: pypto.Tensor(ROW_SHAPE, pypto.DT_FP32),
    draft: pypto.Tensor(ROW_SHAPE, pypto.DT_FP32),
    residual: pypto.Tensor(ROW_SHAPE, pypto.DT_FP32),
    local_mass: pypto.Tensor(MASS_COLUMN, pypto.DT_FP32),
):
    pypto.set_vec_tile_shapes(2, TILE_V)
    delta = pypto.sub(target, draft)
    positive = pypto.mul(pypto.add(delta, pypto.abs(delta)), 0.5)
    row_sum = pypto.sum(positive, 1)
    local_mass[:] = pypto.reshape(row_sum, MASS_COLUMN)
    residual[:] = positive


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)
    options = {"device": "npu:0", "dtype": torch.float32}

    target = torch.rand(PROB_SHAPE, **options)
    draft = torch.rand(PROB_SHAPE, **options)
    target.div_(target.sum(dim=-1, keepdim=True))
    draft.div_(draft.sum(dim=-1, keepdim=True))

    target[0, 0].copy_(draft[0, 0])

    target[0, 1].zero_()
    draft[0, 1].zero_()

    target[0, 2].zero_()
    draft[0, 2].zero_()
    target[0, 2, -1] = 1.0
    draft[0, 2, 0] = 1.0

    tiny = 2.0 ** -22
    target[0, 3].zero_()
    draft[0, 3].zero_()
    target[0, 3, 0] = 1.0 - tiny
    target[0, 3, -1] = tiny
    draft[0, 3, 0] = 1.0

    if V_LOCAL < 129280:
        target[1, 0].copy_(draft[1, 0])
        target[1, 0].mul_(0.5)

    residual_pto = torch.empty_like(target)
    mass_pto = torch.empty(MASS_SHAPE, **options)
    delta_ref = torch.empty_like(target)
    residual_ref = torch.empty_like(target)
    mass_ref = torch.empty_like(mass_pto)

    target_rows = target.view(ROW_SHAPE)
    draft_rows = draft.view(ROW_SHAPE)
    residual_rows = residual_pto.view(ROW_SHAPE)
    mass_column = mass_pto.view(MASS_COLUMN)

    def pto_fn():
        blend_p(target_rows, draft_rows, residual_rows, mass_column)

    def cann_fn():
        torch.sub(target, draft, out=delta_ref)
        torch.clamp_min(delta_ref, 0.0, out=residual_ref)
        torch.sum(residual_ref, dim=-1, out=mass_ref)

    def check_fn():
        residual_pto.fill_(float("nan"))
        mass_pto.fill_(float("nan"))
        pto_fn()
        cann_fn()

        residual_diff = (residual_pto - residual_ref).abs().amax()
        mass_diff = (mass_pto - mass_ref).abs().amax()
        maxdiff = torch.maximum(residual_diff, mass_diff).item()
        if not math.isfinite(maxdiff):
            return float("inf")

        zero_rows_match = ((mass_pto == 0.0) == (mass_ref == 0.0)).all()
        tiny_residual_ok = residual_pto[0, 3, -1] == tiny
        tiny_mass_ok = mass_pto[0, 3] == tiny
        if not (zero_rows_match & tiny_residual_ok & tiny_mass_ok).item():
            return float("inf")
        return maxdiff

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=TOL)
