import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""Dense shortconv + residual + next history, one static shape per process.

Inputs are finite. reset[row] == 1 discards history but admits current.
Weights are ordered oldest to newest. State input and output do not alias.
Without production shape overrides, this is a smoke benchmark only.
"""

import os

import cap_bench_lib
import pypto
import torch
import torch_npu


T = int(os.getenv("CAP_T", "96"))
W = int(os.getenv("ENGRAM_W", "4"))
D_E = int(os.getenv("ENGRAM_D_E", "512"))

if T not in (6, 24, 96, 192):
    raise ValueError("CAP_T must be 6, 24, 96, or 192")
if W < 2 or D_E < 1:
    raise ValueError("ENGRAM_W must be >= 2 and ENGRAM_D_E must be >= 1")

HIST = W - 1
HIST_ROWS = T * HIST
DTYPE = torch.bfloat16
TOL = 0.02

UB_BYTES = 160 * 1024
BUFFER_BUDGET = 10
CHANNEL_LIMIT = min(512, UB_BYTES // (HIST * 4 * BUFFER_BUDGET))
CHANNEL_LIMIT = CHANNEL_LIMIT // 32 * 32
if CHANNEL_LIMIT < 32:
    raise ValueError("History exceeds the UB budget; tap-axis tiling is needed")

CHANNEL_TILE = next(
    width
    for width in range(min(CHANNEL_LIMIT, D_E), 0, -1)
    if D_E % width == 0
)
VEC_TILE = (CHANNEL_TILE + 31) // 32 * 32
CHANNEL_TILES = D_E // CHANNEL_TILE
WORK_TILES = T * CHANNEL_TILES


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def engram_shortconv_state_emit(
    history: pypto.Tensor((HIST_ROWS, D_E), pypto.DT_BF16),
    current: pypto.Tensor((T, D_E), pypto.DT_BF16),
    residual: pypto.Tensor((T, D_E), pypto.DT_BF16),
    weight: pypto.Tensor((W, D_E), pypto.DT_BF16),
    reset: pypto.Tensor((T, 1), pypto.DT_FP32),
    result: pypto.Tensor((T, D_E), pypto.DT_BF16),
    next_history: pypto.Tensor((HIST_ROWS, D_E), pypto.DT_BF16),
):
    pypto.set_vec_tile_shapes(HIST, VEC_TILE)

    for tile in pypto.loop(WORK_TILES, name="row_channels", idx_name="tile"):
        row = tile // CHANNEL_TILES
        channel = (tile % CHANNEL_TILES) * CHANNEL_TILE
        base = row * HIST

        flag = pypto.view(reset, [1, 1], [row, 0])
        keep = pypto.add(pypto.mul(flag, -1.0), 1.0)
        old = pypto.view(history, [HIST, CHANNEL_TILE], [base, channel])
        live = pypto.mul(pypto.cast(old, pypto.DT_FP32), keep)

        taps = pypto.view(weight, [HIST, CHANNEL_TILE], [0, channel])
        terms = pypto.mul(live, pypto.cast(taps, pypto.DT_FP32))
        past = pypto.sum(terms, 0, keepdim=True)

        now = pypto.view(current, [1, CHANNEL_TILE], [row, channel])
        last = pypto.view(weight, [1, CHANNEL_TILE], [HIST, channel])
        newest = pypto.mul(
            pypto.cast(now, pypto.DT_FP32),
            pypto.cast(last, pypto.DT_FP32),
        )
        skip = pypto.view(residual, [1, CHANNEL_TILE], [row, channel])
        value = pypto.add(pypto.add(past, newest), pypto.cast(skip, pypto.DT_FP32))
        pypto.assemble(pypto.cast(value, pypto.DT_BF16), [row, channel], result)

        if HIST > 1:
            carry = pypto.view(live, [HIST - 1, CHANNEL_TILE], [1, 0])
            pypto.assemble(
                pypto.cast(carry, pypto.DT_BF16), [base, channel], next_history
            )
        pypto.assemble(now, [base + HIST - 1, channel], next_history)


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)

    def sample(shape, scale=1.0):
        return (torch.randn(shape, dtype=torch.float32) * scale).to(DTYPE).npu()

    history = sample((T, HIST, D_E))
    current = sample((T, D_E))
    residual = sample((T, D_E), 0.5)
    weight = sample((W, D_E), 0.25 / W**0.5)
    mixed_reset = (torch.arange(T).reshape(T, 1) % 3 == 0).float().npu()
    reset = mixed_reset.clone()

    result_pto = torch.empty_like(current)
    result_ref = torch.empty_like(current)
    next_pto = torch.empty_like(history)
    next_ref = torch.empty_like(history)
    history_flat = history.view(HIST_ROWS, D_E)
    next_flat = next_pto.view(HIST_ROWS, D_E)
    conv_weight = weight.transpose(0, 1).unsqueeze(1).float().contiguous()

    def pto_fn():
        engram_shortconv_state_emit(
            history_flat, current, residual, weight, reset, result_pto, next_flat
        )

    def cann_fn():
        keep = (1.0 - reset).to(DTYPE).unsqueeze(-1)
        live = history * keep
        window = torch.cat((live, current.unsqueeze(1)), dim=1)
        conv = torch.nn.functional.conv1d(
            window.transpose(1, 2).float(), conv_weight, groups=D_E
        )
        torch.add(conv.squeeze(-1), residual, out=result_ref)
        next_ref.copy_(window[:, 1:, :])

    def check_fn():
        maxdiff = 0.0
        try:
            for pattern in (0, 1, None):
                if pattern is None:
                    reset.copy_(mixed_reset)
                else:
                    reset.fill_(pattern)

                result_pto.fill_(float("nan"))
                next_pto.fill_(float("nan"))
                pto_fn()
                cann_fn()
                diff = (result_pto.float() - result_ref.float()).abs().amax().item()
                if not diff < float("inf") or not torch.equal(next_pto, next_ref):
                    return float("inf")
                maxdiff = max(maxdiff, diff)
        finally:
            reset.copy_(mixed_reset)
            torch.npu.synchronize()
        return maxdiff

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=TOL)
