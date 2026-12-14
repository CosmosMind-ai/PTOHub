import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""FULL_DECODE_ONLY: moe_aligned_expert_residual.

T=24 默认；CAP_T=96 python kernel_cap.py 测另一静态档。每进程只报一条
CAP_BENCH。30 us 是整段 replay 的待测门槛，不是预估值。

两条路径都从同一份未对齐专家输出和行映射开始，在捕获区内执行相同的
CANN index_select。映射是上游输入；不预先对齐专家输出，不改路由布局。
CANN 对照使用镜像的 torch_npu ATen 算子链，不假定存在专用融合接口。
"""

import math
import os

import torch
import torch_npu
import pypto

import cap_bench_lib


T = int(os.environ.get("CAP_T", "24"))
if T not in (24, 96):
    raise ValueError("CAP_T must be 24 or 96")

TOPK = 6
HIDDEN = 5120
ROWS = T * TOPK
TOL = 0.0078125


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def moe_aligned_expert_residual(
    aligned: pypto.Tensor((T, TOPK, HIDDEN), pypto.DT_BF16),
    weights: pypto.Tensor((T, TOPK), pypto.DT_FP32),
    residual: pypto.Tensor((T, HIDDEN), pypto.DT_BF16),
    out: pypto.Tensor((T, HIDDEN), pypto.DT_BF16),
):
    pypto.set_vec_tile_shapes(6, 640)
    expert_rows = pypto.reshape(aligned, [ROWS, HIDDEN])
    weight_rows = pypto.reshape(weights, [ROWS, 1])
    weighted = pypto.mul(pypto.cast(expert_rows, pypto.DT_FP32), weight_rows)

    pypto.set_vec_tile_shapes(1, 6, 640)
    weighted_slots = pypto.reshape(weighted, [T, TOPK, HIDDEN])
    routed = pypto.sum(weighted_slots, 1, True)

    pypto.set_vec_tile_shapes(1, 640)
    routed_rows = pypto.reshape(routed, [T, HIDDEN])
    result = pypto.add(routed_rows, pypto.cast(residual, pypto.DT_FP32))
    out[:] = pypto.cast(result, pypto.DT_BF16)


def build():
    torch.npu.set_device(0)
    rng = torch.Generator(device="cpu").manual_seed(0)

    raw = torch.empty((ROWS, HIDDEN), dtype=torch.bfloat16)
    raw.uniform_(-1.0, 1.0, generator=rng)
    raw = raw.npu()
    row_ids = torch.randperm(ROWS, generator=rng, dtype=torch.int64).npu()

    weights = torch.rand((T, TOPK), generator=rng, dtype=torch.float32)
    weights = (weights / weights.sum(dim=1, keepdim=True)).npu()

    residual = torch.empty((T, HIDDEN), dtype=torch.bfloat16)
    residual.uniform_(-1.0, 1.0, generator=rng)
    residual = residual.npu()

    pto_aligned_rows = torch.empty_like(raw)
    cann_aligned_rows = torch.empty_like(raw)
    pto_aligned = pto_aligned_rows.view(T, TOPK, HIDDEN)
    cann_aligned = cann_aligned_rows.view(T, TOPK, HIDDEN)
    pto_out = torch.empty_like(residual)
    cann_out = torch.empty_like(residual)

    cann_experts_fp32 = torch.empty_like(cann_aligned, dtype=torch.float32)
    cann_weighted = torch.empty_like(cann_experts_fp32)
    cann_weight_cols = weights.view(T, TOPK, 1)
    cann_routed = torch.empty_like(residual, dtype=torch.float32)
    cann_residual_fp32 = torch.empty_like(cann_routed)

    def pto_fn():
        torch.index_select(raw, 0, row_ids, out=pto_aligned_rows)
        moe_aligned_expert_residual(pto_aligned, weights, residual, pto_out)

    def cann_fn():
        torch.index_select(raw, 0, row_ids, out=cann_aligned_rows)
        cann_experts_fp32.copy_(cann_aligned)
        torch.mul(cann_experts_fp32, cann_weight_cols, out=cann_weighted)
        torch.sum(cann_weighted, dim=1, out=cann_routed)
        cann_residual_fp32.copy_(residual)
        cann_routed.add_(cann_residual_fp32)
        cann_out.copy_(cann_routed)

    def check_fn():
        pto_fn()
        cann_fn()
        maxdiff = (pto_out.float() - cann_out.float()).abs().max().item()
        return maxdiff if math.isfinite(maxdiff) else float("inf")

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=TOL)
