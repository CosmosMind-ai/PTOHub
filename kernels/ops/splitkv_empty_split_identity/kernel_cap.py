import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""独立 split-KV merge 语义验证；不注册生产挂点。

每个进程只使用一组静态形状。默认 T=24、S=4；
可用 SPLITKV_T=96 SPLITKV_S=8 python kernel_cap.py 运行另一档。
S=8 使用固定的成对加法树，仅用于合成验证，不代表生产归约顺序。
"""

import math
import os

import torch
import torch_npu

import cap_bench_lib


TOKENS = int(os.environ.get("SPLITKV_T", "24"))
SPLITS = int(os.environ.get("SPLITKV_S", "4"))
HEADS = 64
WIDTH = 512
ROWS = TOKENS * HEADS
TOL = math.nextafter(0.02, 0.0)


def pairwise_sum(parts):
    """S=4 时为 (0+1)+(2+3)；S=8 时再合并两棵四叶子树。"""
    while len(parts) > 1:
        parts = tuple(
            parts[index] + parts[index + 1]
            for index in range(0, len(parts), 2)
        )
    return parts[0]


def merge_into(partial, lse, valid, out):
    masked_lse = lse.masked_fill(~valid, float("-inf"))
    empty = ~valid.any(dim=0, keepdim=True)
    peak = masked_lse.amax(dim=0, keepdim=True).masked_fill(empty, 0.0)
    weights = (masked_lse - peak).exp()

    invalid_values = (~valid).unsqueeze(-1)
    values = partial.masked_fill(invalid_values, 0.0).float()
    weighted = values * weights.unsqueeze(-1)

    numerator = pairwise_sum(weighted.unbind(dim=0))
    mass = pairwise_sum(weights.unbind(dim=0))
    safe_mass = mass.masked_fill(empty.squeeze(0), 1.0)
    out.copy_(numerator / safe_mass.unsqueeze(-1))


def reference_into(partial, lse, valid, out):
    peak = torch.where(valid, lse, float("-inf")).amax(dim=0)
    has_value = valid.any(dim=0)
    peak = torch.where(has_value, peak, 0.0)

    weights = []
    terms = []
    for split in range(SPLITS):
        live = valid[split]
        clean_lse = torch.where(live, lse[split], peak)
        weight = torch.where(live, (clean_lse - peak).exp(), 0.0)
        value = torch.where(live.unsqueeze(-1), partial[split].float(), 0.0)
        weights.append(weight)
        terms.append(value * weight.unsqueeze(-1))

    mass = pairwise_sum(tuple(weights))
    safe_mass = torch.where(has_value, mass, 1.0)
    out.copy_(pairwise_sum(tuple(terms)) / safe_mass.unsqueeze(-1))


def make_inputs():
    """为每种形状同时构造全有效、空中槽、空尾槽、单有效和全空行。"""
    rng = torch.Generator(device="cpu").manual_seed(0)
    partial = (
        2.0 * torch.rand((SPLITS, ROWS, WIDTH), generator=rng) - 1.0
    ).to(torch.bfloat16)
    lse = 40.0 * torch.randn((SPLITS, ROWS), generator=rng)
    lse[:, ::2] += 1000.0

    valid = torch.ones((SPLITS, ROWS), dtype=torch.bool)
    valid[1, 1::5] = False
    valid[-1, 2::5] = False
    valid[:, 3::5] = False
    valid[-1, 3::5] = True
    valid[:, 4::5] = False

    invalid = ~valid
    lse.masked_fill_(invalid, float("nan"))
    lse[1::2].masked_fill_(invalid[1::2], float("inf"))
    partial.masked_fill_(invalid.unsqueeze(-1), float("nan"))
    partial[..., 1::2].masked_fill_(invalid.unsqueeze(-1), float("inf"))
    return partial, lse, valid


def build():
    if TOKENS not in (24, 96, 192) or SPLITS not in (4, 8):
        raise ValueError("expected SPLITKV_T in {24,96,192}, SPLITKV_S in {4,8}")

    torch.npu.set_device(0)
    partial_cpu, lse_cpu, valid_cpu = make_inputs()
    partial = partial_cpu.npu()
    lse = lse_cpu.npu()
    valid = valid_cpu.npu()
    out = torch.empty((ROWS, WIDTH), device=partial.device, dtype=torch.bfloat16)
    ref = torch.empty_like(out)

    def pto_fn():
        merge_into(partial, lse, valid, out)

    def cann_fn():
        reference_into(partial, lse, valid, ref)

    def check_fn():
        pto_fn()
        cann_fn()
        actual = out.cpu().float()
        expected = ref.cpu().float()
        if not torch.isfinite(actual).all() or not torch.isfinite(expected).all():
            return float("inf")

        empty = ~valid_cpu.any(dim=0)
        single = valid_cpu.sum(dim=0) == 1
        single_rows = torch.nonzero(single, as_tuple=True)[0]
        single_splits = valid_cpu[:, single].to(torch.int64).argmax(dim=0)
        single_expected = partial_cpu[single_splits, single_rows].float()

        for result in (actual, expected):
            empty_out = result[empty]
            if (empty_out != 0).any() or torch.signbit(empty_out).any():
                return float("inf")
            if not torch.equal(result[single], single_expected):
                return float("inf")

        return (actual - expected).abs().max().item()

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    print("SPLITKV_DIAGNOSTIC synthetic_only=1 pypto_jit=0 production_eligible=0")
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=TOL)
