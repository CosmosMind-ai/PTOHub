import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
import math
import os

import torch
import torch_npu
import pypto

import cap_bench_lib


TOKENS = int(os.environ.get("TERMINAL_BIND_T", "96"))
HIDDEN = 5120
PROBE_VOCAB = 256
EPSILON = 1e-6
TOL = 0.02

if TOKENS not in (24, 96):
    raise ValueError("TERMINAL_BIND_T must be 24 or 96")


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def materialize_terminal_norm(
    rows: pypto.Tensor((TOKENS, HIDDEN), pypto.DT_BF16),
    weight: pypto.Tensor((HIDDEN,), pypto.DT_BF16),
    output: pypto.Tensor((TOKENS, HIDDEN), pypto.DT_BF16),
):
    pypto.set_vec_tile_shapes(4, 1280)
    output[:] = pypto.rms_norm(rows, weight, epsilon=EPSILON)


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)

    rows = torch.randn(TOKENS, HIDDEN, dtype=torch.bfloat16).npu()
    norm_weight = torch.randn(HIDDEN, dtype=torch.bfloat16).npu()
    head_weight = torch.randn(HIDDEN, PROBE_VOCAB, dtype=torch.bfloat16).npu()

    terminal_norm = torch.zeros(TOKENS, HIDDEN, dtype=torch.bfloat16).npu()
    staged_head_input = torch.zeros(TOKENS, HIDDEN, dtype=torch.bfloat16).npu()

    for head_input in (terminal_norm, staged_head_input):
        if head_input.stride() != (HIDDEN, 1) or head_input.storage_offset() != 0:
            raise RuntimeError("expected a dense, zero-offset BF16 head input")

    materialize_terminal_norm(rows, norm_weight, terminal_norm)
    torch.npu.synchronize()

    def pto_fn():
        return torch.mm(terminal_norm, head_weight)

    def cann_fn():
        staged_head_input.copy_(terminal_norm)
        return torch.mm(staged_head_input, head_weight)

    def check_fn():
        staged_head_input.fill_(float("nan"))
        direct_logits = pto_fn()
        staged_logits = cann_fn()
        cann_norm, _ = torch_npu.npu_rms_norm(
            rows, norm_weight, epsilon=EPSILON
        )

        norm_error = (terminal_norm.float() - cann_norm.float()).abs().max()
        layout_error = (
            terminal_norm.float() - staged_head_input.float()
        ).abs().max()
        logits_error = (direct_logits.float() - staged_logits.float()).abs().max()
        maxdiff = torch.maximum(
            norm_error, torch.maximum(layout_error, logits_error)
        ).item()
        return maxdiff if math.isfinite(maxdiff) else float("inf")

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=TOL)
