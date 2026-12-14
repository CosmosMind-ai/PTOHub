import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""Standalone synthetic SplitKV smoke bench; not a production merge benchmark.

Inputs are contiguous FP32 tensors. All payloads and LSEs, including masked
entries, must be finite. LSEs in the fixture lie in [-120, 120]. The mask
contains only FP32 0 or 1. All-empty rows produce BF16 zero.

Only the synthetic PyTorch baseline is timed here. Production remains
ineligible until a separate merge is observed in AscendMLAImpl.forward.
"""

import math

import torch
import torch_npu
import pypto

import cap_bench_lib


TOKENS, HEADS, SPLITS, WIDTH = 12, 64, 4, 512
ROWS = TOKENS * HEADS
PARTITIONS = ROWS * SPLITS
EMPTY_LOGIT = -1.0e30
TOL = 0.02


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def mla_splitkv_lse_fold(
    partial: pypto.Tensor((PARTITIONS, WIDTH), pypto.DT_FP32),
    lse: pypto.Tensor((ROWS, SPLITS), pypto.DT_FP32),
    valid: pypto.Tensor((ROWS, SPLITS), pypto.DT_FP32),
    out: pypto.Tensor((ROWS, WIDTH), pypto.DT_BF16),
):
    pypto.set_vec_tile_shapes(32, 4)
    invalid = pypto.sub(pypto.mul(valid, -1.0), -1.0)
    logits = pypto.add(
        pypto.mul(lse, valid),
        pypto.mul(invalid, EMPTY_LOGIT),
    )
    weights = pypto.reshape(
        pypto.mul(pypto.softmax(logits, -1), valid),
        [PARTITIONS, 1],
    )

    pypto.set_vec_tile_shapes(4, 512)
    weighted = pypto.reshape(
        pypto.mul(partial, weights),
        [ROWS, SPLITS * WIDTH],
    )
    low = pypto.add(weighted[:, :WIDTH], weighted[:, WIDTH:2 * WIDTH])
    high = pypto.add(
        weighted[:, 2 * WIDTH:3 * WIDTH],
        weighted[:, 3 * WIDTH:4 * WIDTH],
    )
    out[:] = pypto.cast(pypto.add(low, high), pypto.DT_BF16)


def build():
    torch.npu.set_device(0)
    device = torch.device("npu:0")
    generator = torch.Generator(device="cpu").manual_seed(0)

    partial_host = torch.randn(
        (PARTITIONS, WIDTH), generator=generator, dtype=torch.float32
    )
    lse_host = 10.0 * torch.randn(
        (ROWS, SPLITS), generator=generator, dtype=torch.float32
    )
    valid_host = torch.ones((ROWS, SPLITS), dtype=torch.bool)

    valid_host[0::8] = False
    valid_host[1::8, 1::2] = False
    for split in range(SPLITS):
        valid_host[2 + split::8] = False
        valid_host[2 + split::8, split] = True
    lse_host[~valid_host] = 120.0
    lse_host[1::8, 0] = -120.0
    lse_host[1::8, 2] = -119.0
    lse_host[7::8] = torch.tensor([120.0, 119.0, -119.0, -120.0])

    partial = partial_host.to(device)
    partial_ref = partial.view(ROWS, SPLITS, WIDTH)
    lse = lse_host.to(device)
    valid = valid_host.to(device=device, dtype=torch.float32)

    pto_out = torch.empty((ROWS, WIDTH), device=device, dtype=torch.bfloat16)
    cann_out = torch.empty_like(pto_out)
    cann_acc = torch.empty((ROWS, WIDTH), device=device, dtype=torch.float32)

    def pto_fn():
        mla_splitkv_lse_fold(partial, lse, valid, pto_out)

    def cann_fn():
        mask = valid != 0.0
        live_row = mask.any(dim=-1, keepdim=True)
        logits = lse.masked_fill(~mask, float("-inf"))
        logits = torch.where(live_row, logits, 0.0)
        weights = torch.softmax(logits, dim=-1)
        safe_partial = partial_ref.masked_fill(~mask.unsqueeze(-1), 0.0)
        weighted = safe_partial * weights.unsqueeze(-1)
        torch.sum(weighted, dim=1, out=cann_acc)
        cann_out.copy_(cann_acc)

    def check_fn():
        pto_out.fill_(float("nan"))
        cann_out.fill_(float("nan"))
        pto_fn()
        cann_fn()

        got = pto_out.float()
        ref = cann_out.float()
        empty_ok = (got[0::8] == 0).all() & (ref[0::8] == 0).all()
        finite_ok = torch.isfinite(got).all() & torch.isfinite(ref).all()
        peak = ref.abs().amax().clamp_min(torch.finfo(torch.float32).tiny)
        maxdiff = (got - ref).abs().amax() / peak
        return torch.where(empty_ok & finite_ok, maxdiff, float("inf")).item()

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    print(
        "SPLITKV_SCOPE=synthetic_smoke production_eligible=0 "
        "shape=T12_H64_S4_D512",
        flush=True,
    )
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(
        pto_fn, cann_fn, maxdiff, tol=math.nextafter(TOL, 0.0)
    )
