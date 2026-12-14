import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""MLA 逐行动态量化的自包含 NPUGraph 冒烟 bench。

默认 T=24、64 头、rank=512。512 仅是合成 fixture 默认值；
用 MLA_BENCH_T=96 选择另一 bucket，用 MLA_LATENT_RANK 指定挂点实测 rank。
不加载模型、不修改 runner、不访问 page table。

build() 保留 harness 的三闭包接口。名为 pto_fn 的闭包实际走 CANN
融合算子；CAP_BENCH 只用于检查冒烟路径，不是 PTO 性能证据。
"""

import math
import os

import torch
import torch_npu

import cap_bench_lib


HEADS = 64
QMAX = 127.0
TOL = 0.02


def build():
    tokens = int(os.environ.get("MLA_BENCH_T", "24"))
    rank = int(os.environ.get("MLA_LATENT_RANK", "512"))
    if tokens not in (24, 96) or rank <= 0:
        raise ValueError("Expected MLA_BENCH_T in {24, 96} and MLA_LATENT_RANK > 0")

    torch.npu.set_device(0)
    generator = torch.Generator(device="cpu").manual_seed(0)
    sample = torch.randn((tokens, HEADS, rank), generator=generator)
    sample[..., 0] = 1.0
    merged = sample.to(torch.bfloat16).npu()
    rows = merged.view(tokens * HEADS, rank)

    ref_quant = torch.empty_like(merged, dtype=torch.int8)
    ref_scale = torch.empty(
        (tokens, HEADS), dtype=torch.float32, device=merged.device
    )
    ref_quant_rows = ref_quant.view(tokens * HEADS, rank)
    ref_scale_rows = ref_scale.view(tokens * HEADS)

    fused_outputs = None

    def pto_fn():
        nonlocal fused_outputs
        fused_outputs = torch_npu.npu_dynamic_quant(rows)

    def cann_fn():
        values = rows.float()
        absmax = values.abs().amax(dim=-1, keepdim=True)
        multiplier = absmax.reciprocal() * QMAX
        quant_tmp = (values * multiplier).round().clamp(-QMAX, QMAX).to(torch.int8)
        scale_tmp = absmax / QMAX
        ref_quant_rows.copy_(quant_tmp)
        ref_scale_rows.copy_(scale_tmp.squeeze(-1))

    def check_fn():
        pto_fn()
        cann_fn()
        quant_rows, scale_rows = fused_outputs
        if (
            quant_rows.shape != rows.shape
            or quant_rows.dtype != torch.int8
            or scale_rows.shape != (tokens * HEADS,)
            or scale_rows.dtype != torch.float32
            or not quant_rows.is_contiguous()
            or not scale_rows.is_contiguous()
        ):
            raise RuntimeError("Unexpected npu_dynamic_quant output ABI")

        quant = quant_rows.view(tokens, HEADS, rank)
        scale = scale_rows.view(tokens, HEADS)
        quant_error = (quant.float() - ref_quant.float()).abs().amax() / QMAX
        scale_error = ((scale - ref_scale).abs() / ref_scale).amax()
        maxdiff = torch.maximum(quant_error, scale_error).item()
        return maxdiff if math.isfinite(maxdiff) else float("inf")

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    print("BENCH_KIND=cann_fused_smoke_only")
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=TOL)
