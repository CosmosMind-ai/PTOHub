import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""MLA fixed split-KV merge/writeback 的独立 NPU replay 冒烟测试。

运行:
    MLA_CAPTURE_T=24 python kernel_cap.py
    MLA_CAPTURE_T=96 python kernel_cap.py

CAP_BENCH 的 pto_us/cann_us 字段在本文件中分别对应 Torch NPU
候选和合成四段参考链，仅用于检验 harness，不用于生产立项。
"""

import os
import sys

import torch
import torch_npu

import cap_bench_lib


HEADS = 64
SPLITS = 4
LATENT = 512
TOL = 0.02


def build():
    capture_t = int(os.environ.get("MLA_CAPTURE_T", "24"))
    if capture_t not in (24, 96):
        raise ValueError("MLA_CAPTURE_T 只支持 24 或 96")

    torch.npu.set_device(0)

    rows = capture_t * HEADS
    generator = torch.Generator().manual_seed(0)
    lse_cpu = torch.randn(rows, SPLITS, generator=generator)
    partial_cpu = torch.empty(rows, SPLITS, LATENT, dtype=torch.float32)
    partial_cpu.uniform_(-1.0, 1.0, generator=generator)

    lse_cpu[::7, 1] = -torch.inf
    lse_cpu[::11, 2:] = -torch.inf
    lse_cpu[1::13, 0] += 80.0

    lse = lse_cpu.npu()
    partial = partial_cpu.npu()
    partial_by_row = partial.view(rows, SPLITS, LATENT)

    out_shape = (capture_t, HEADS, LATENT)
    out_candidate = torch.empty(
        out_shape, dtype=torch.bfloat16, device=lse.device
    )
    out_reference = torch.empty_like(out_candidate)

    def pto_fn():
        weights = torch.softmax(lse, dim=1)
        merged = torch.bmm(weights.view(rows, 1, SPLITS), partial_by_row)
        out_candidate.copy_(merged.view(out_shape))

    def cann_fn():
        row_max = torch.amax(lse, dim=1, keepdim=True)
        numerators = torch.exp(lse - row_max)
        weights = numerators / numerators.sum(dim=1, keepdim=True)
        merged = (partial * weights.unsqueeze(-1)).sum(dim=1)
        out_reference.copy_(merged.view(out_shape))

    def check_fn():
        pto_fn()
        cann_fn()
        candidate = out_candidate.cpu().float()
        reference = out_reference.cpu().float()
        if not (
            torch.isfinite(candidate).all().item()
            and torch.isfinite(reference).all().item()
        ):
            return float("inf")
        return (candidate - reference).abs().max().item()

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    print(
        "SMOKE_ONLY: Torch NPU vs synthetic reference; not a production verdict",
        file=sys.stderr,
        flush=True,
    )
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=TOL)
