import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""Standalone capture bench: MLA split merge -> BF16 -> projection layout.

Synthetic pack ABI:
  partial: FP32 [T * 64, S, 512], normalized within each split.
  lse: FP32 [T * 64, S], natural-log LSE.
  dst: contiguous BF16 [T * 64, 512], row = token * 64 + head.

Empty slots in mixed rows have -inf LSE and finite payload. Fully masked
rows are packed as all-zero payload with one finite dummy LSE. This is an
input ABI, not an extra operation in either timed chain.

The synthetic CANN merge produces [head, token, width]. Its BF16 result
is physically copied into [token, head, width]. The PTO input is already
in projection row order, so the JIT writes that output order directly.
"""

import math
import os

import cap_bench_lib
import pypto
import torch
import torch_npu


TOKENS = int(os.environ.get("MLA_CAPTURE_T", "24"))
SPLITS = int(os.environ.get("MLA_CAPTURE_SPLIT", "4"))
HEADS = 64
WIDTH = 512
ROWS = TOKENS * HEADS
TOL = math.nextafter(0.02, 0.0)

if TOKENS not in (6, 24, 96, 192) or SPLITS not in (2, 4, 8):
    raise ValueError("Expected MLA_CAPTURE_T=6|24|96|192 and MLA_CAPTURE_SPLIT=2|4|8")


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def emit(
    partial: pypto.Tensor((ROWS, SPLITS, WIDTH), pypto.DT_FP32),
    lse: pypto.Tensor((ROWS, SPLITS), pypto.DT_FP32),
    dst: pypto.Tensor((ROWS, WIDTH), pypto.DT_BF16),
):
    pypto.set_vec_tile_shapes(16, SPLITS)
    weights = pypto.softmax(lse, -1)

    pypto.set_vec_tile_shapes(4, 128)
    flat_partial = pypto.reshape(partial, [ROWS * SPLITS, WIDTH])
    flat_weights = pypto.reshape(weights, [ROWS * SPLITS, 1])
    weighted = pypto.mul(flat_partial, flat_weights)

    pypto.set_vec_tile_shapes(2, SPLITS, 128)
    merged = pypto.sum(pypto.reshape(weighted, [ROWS, SPLITS, WIDTH]), 1)

    pypto.set_vec_tile_shapes(4, 128)
    dst[:] = pypto.cast(pypto.reshape(merged, [ROWS, WIDTH]), pypto.DT_BF16)


def _make_inputs():
    generator = torch.Generator(device="cpu").manual_seed(0)
    partial = torch.randn(
        ROWS, SPLITS, WIDTH, generator=generator, dtype=torch.float32
    )
    lse = torch.randn(ROWS, SPLITS, generator=generator, dtype=torch.float32)
    lse.mul_(4.0)

    live = torch.ones(ROWS, SPLITS, dtype=torch.bool)
    live[1::3, 1::2] = False
    live[2::3] = False
    empty = ~live.any(dim=1)

    lse.masked_fill_(~live, -torch.inf)
    lse[empty, 0] = 0.0
    partial[empty] = 0.0
    return partial, lse, live, empty


def _oracle(partial, lse, live, empty):
    """Check mask semantics independently of the packed dummy LSE."""
    active = ~empty
    active_lse = lse[active].double().masked_fill(~live[active], -torch.inf)
    weights = torch.softmax(active_lse, dim=1)
    active_partial = partial[active]

    merged = torch.zeros(active_lse.shape[0], WIDTH, dtype=torch.float64)
    for split_index in range(SPLITS):
        merged.add_(active_partial[:, split_index, :] * weights[:, split_index, None])

    expected = torch.zeros(ROWS, WIDTH, dtype=torch.bfloat16)
    expected[active] = merged.to(torch.bfloat16)
    return expected


def build():
    torch.npu.set_device(0)
    host_partial, host_lse, live, empty = _make_inputs()
    partial = host_partial.npu()
    lse = host_lse.npu()

    pto_dst = torch.empty((ROWS, WIDTH), dtype=torch.bfloat16, device=partial.device)
    cann_dst = torch.empty_like(pto_dst)
    cann_projection = cann_dst.view(TOKENS, HEADS, WIDTH)
    partial_ht = partial.view(TOKENS, HEADS, SPLITS, WIDTH).transpose(0, 1)

    def pto_fn():
        emit(partial, lse, pto_dst)

    def cann_chain():
        weights = torch.softmax(lse, dim=1)
        weights_ht = weights.view(TOKENS, HEADS, SPLITS).transpose(0, 1)
        merged_ht = (partial_ht * weights_ht.unsqueeze(-1)).sum(dim=2)
        cast_ht = merged_ht.to(dtype=torch.bfloat16)
        cann_projection.copy_(cast_ht.transpose(0, 1))
        return cast_ht

    def cann_fn():
        cann_chain()

    def check_fn():
        pto_fn()
        cast_ht = cann_chain()

        if not cast_ht.is_contiguous():
            raise RuntimeError("Expected a contiguous head-major CANN cast result")

        pto_output = pto_dst.cpu().float()
        cann_output = cann_dst.cpu().float()
        expected = _oracle(host_partial, host_lse, live, empty).float()

        for output in (pto_output, cann_output):
            if not torch.isfinite(output).all().item():
                return math.inf
            masked_output = output[empty]
            if torch.count_nonzero(masked_output).item():
                return math.inf
            if torch.signbit(masked_output).any().item():
                return math.inf

        scale = expected.abs().amax().item()
        return max(
            (pto_output - cann_output).abs().amax().item(),
            (pto_output - expected).abs().amax().item(),
            (cann_output - expected).abs().amax().item(),
        ) / max(scale, torch.finfo(torch.float32).tiny)

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=TOL)
