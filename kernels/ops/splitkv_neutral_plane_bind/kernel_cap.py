import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""kernel_cap.py — splitkv_neutral_plane_bind, FULL_DECODE_ONLY, T=24.

Split-ready ABI:
  partial[16, 1536, 512]: BF16 split-local normalized attention outputs.
  lse[16, 1536]: FP32 split-local logsumexp.
  valid[16, 1536]: FP32 0/1 predicate, published by the split producer.
  out[1536, 512]: caller-owned BF16 merge output; empty rows produce zero.

The predicate is data, not a graph specialization key. Invalid slots may hold
stale finite values; they are not rewritten by PTO. This arithmetic lowering
requires finite partials and finite LSE in [-1e4, 1e4], including stale slots.
One-time initialization is sufficient only if all later producer writes
preserve that invariant. If the production producer can leave NaN/Inf in an
invalid slot, do not bind this kernel: multiplication by zero is not select.

Both timed paths start at split-ready and end with the caller's output written.
The CANN path neutralizes the tail and calls native npu_attention_update.
Its functional API returns a tensor, so the copy into the caller's persistent
output is timed. Do not generalize a win to a CANN path with a different output
ABI or no standalone tail clear. The 40 us replay-time screen is applied to
the harness result, not to eager timings. No device result is assumed here.
"""

import torch
import torch_npu
import pypto

import cap_bench_lib


TOKENS = 24
HEADS = 64
SPLITS = 16
WIDTH = 512
ROWS = TOKENS * HEADS
SPLIT_ROWS = SPLITS * ROWS
ROW_WIDTH = ROWS * WIDTH
NEUTRAL_LSE = -1.0e30
TOL = 0.02


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def splitkv_fold(
    partial: pypto.Tensor((SPLITS, ROWS, WIDTH), pypto.DT_BF16),
    lse: pypto.Tensor((SPLITS, ROWS), pypto.DT_FP32),
    valid: pypto.Tensor((SPLITS, ROWS), pypto.DT_FP32),
    out: pypto.Tensor((ROWS, WIDTH), pypto.DT_BF16),
):
    pypto.set_vec_tile_shapes(16, 256)

    invalid = pypto.sub(pypto.full((SPLITS, ROWS), 1.0, pypto.DT_FP32), valid)
    scores = pypto.add(lse, pypto.mul(invalid, NEUTRAL_LSE))
    weights = pypto.mul(pypto.softmax(scores, 0), valid)
    weight_rows = pypto.reshape(weights, (SPLIT_ROWS, 1))
    partial_rows = pypto.cast(
        pypto.reshape(partial, (SPLIT_ROWS, WIDTH)), pypto.DT_FP32
    )
    weighted = pypto.mul(partial_rows, weight_rows)
    merged = pypto.sum(pypto.reshape(weighted, (SPLITS, ROW_WIDTH)), 0, True)
    out[:] = pypto.cast(pypto.reshape(merged, (ROWS, WIDTH)), pypto.DT_BF16)


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)
    device = torch.device("npu:0")

    token_ids = torch.arange(TOKENS, device=device, dtype=torch.int32)
    split_ids = torch.arange(SPLITS, device=device, dtype=torch.int32)
    counts = (token_ids * 7) % (SPLITS + 1)
    live = (
        (split_ids[:, None, None] < counts[None, :, None])
        .expand(SPLITS, TOKENS, HEADS)
        .reshape(SPLITS, ROWS)
        .contiguous()
    )
    valid = live.to(torch.float32)
    partial = torch.randn(
        (SPLITS, ROWS, WIDTH), dtype=torch.bfloat16, device=device
    )
    lse = torch.randn((SPLITS, ROWS), dtype=torch.float32, device=device) * 4.0
    partial.masked_fill_(~live[:, :, None], 1024.0)
    lse.masked_fill_(~live, 9000.0)

    partial_cann = partial.clone()
    lse_cann = lse.clone()
    invalid_cann = torch.empty((SPLITS, ROWS), dtype=torch.bool, device=device)
    invalid_payload_cann = invalid_cann.unsqueeze(-1)
    cann_partials = list(partial_cann.unbind(0))
    cann_lses = list(lse_cann.unbind(0))
    out_pto = torch.empty((ROWS, WIDTH), dtype=torch.bfloat16, device=device)
    out_cann = torch.empty_like(out_pto)

    def pto_fn():
        splitkv_fold(partial, lse, valid, out_pto)

    def cann_fn():
        torch.eq(valid, 0.0, out=invalid_cann)
        partial_cann.masked_fill_(invalid_payload_cann, 0.0)
        lse_cann.masked_fill_(invalid_cann, NEUTRAL_LSE)
        merged, _ = torch_npu.npu_attention_update(cann_lses, cann_partials, 0)
        out_cann.copy_(merged.reshape_as(out_cann))

    def check_case():
        partial_cann.copy_(partial)
        lse_cann.copy_(lse)
        pto_fn()
        cann_fn()

        live_cpu = valid.cpu().bool()
        scores = lse.cpu().double().masked_fill(~live_cpu, -torch.inf)
        empty = ~live_cpu.any(dim=0)
        scores[:, empty] = 0.0
        weights = scores.softmax(dim=0).masked_fill(~live_cpu, 0.0)
        expected = (weights[:, :, None] * partial.cpu().double()).sum(dim=0)
        expected = expected.to(torch.bfloat16).float()
        got_pto = out_pto.cpu().float()
        got_cann = out_cann.cpu().float()

        if not torch.isfinite(got_pto).all() or not torch.isfinite(got_cann).all():
            return float("inf")
        if torch.count_nonzero(got_pto[empty]) or torch.count_nonzero(got_cann[empty]):
            return float("inf")
        return max(
            (got_pto - got_cann).abs().max().item(),
            (got_pto - expected).abs().max().item(),
            (got_cann - expected).abs().max().item(),
        )

    def check_fn():
        first = check_case()
        valid.copy_(1.0 - valid)
        try:
            second = check_case()
        finally:
            valid.copy_(live)
            partial_cann.copy_(partial)
            lse_cann.copy_(lse)
        return max(first, second)

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=TOL)
