import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""独立 smoke bench，每进程运行一个静态档位。

PTO_T=24|96，PTO_SPLIT=4|8。CAP_BENCH 只用于正确性和捕获初筛。
输入 ABI：BF16 partial [T*64, S, 512]，FP32 自然对数 LSE [T*64, S]。
partial 已在 split 内归一化。空 split 的 LSE 为 -inf，partial 有限；
每行至少一个有限 LSE。不支持全空行或需要物理转置的投影布局。
"""

import math
import os

import torch
import torch_npu
import pypto

import cap_bench_lib


TOKENS = int(os.environ.get("PTO_T", "24"))
SPLITS = int(os.environ.get("PTO_SPLIT", "4"))
HEADS = 64
VALUE_WIDTH = 512

if TOKENS not in (24, 96) or SPLITS not in (4, 8):
    raise ValueError("PTO_T must be 24 or 96; PTO_SPLIT must be 4 or 8")

ROWS = TOKENS * HEADS
PARTIAL_SHAPE = (ROWS, SPLITS, VALUE_WIDTH)
LSE_SHAPE = (ROWS, SPLITS)
WEIGHT_SHAPE = (ROWS, SPLITS, 1)
FOLDED_SHAPE = (ROWS, VALUE_WIDTH)
PROJECTION_SHAPE = (TOKENS, HEADS * VALUE_WIDTH)
TOL = math.nextafter(0.02, 0.0)


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def splitkv_dense_fold_projection_sink(
    partial: pypto.Tensor(PARTIAL_SHAPE, pypto.DT_BF16),
    lse: pypto.Tensor(LSE_SHAPE, pypto.DT_FP32),
    projection_rows: pypto.Tensor(FOLDED_SHAPE, pypto.DT_BF16),
):
    pypto.set_vec_tile_shapes(16, SPLITS)
    row_max = pypto.amax(lse, -1, keepdim=True)
    numerators = pypto.exp(pypto.sub(lse, row_max))
    denominator = pypto.sum(numerators, -1, keepdim=True)
    weights = pypto.div(numerators, denominator)

    pypto.set_vec_tile_shapes(4, SPLITS, 128)
    weight_columns = pypto.reshape(weights, WEIGHT_SHAPE)
    scaled = pypto.mul(pypto.cast(partial, pypto.DT_FP32), weight_columns)
    folded = pypto.sum(scaled, 1, keepdim=False)

    pypto.set_vec_tile_shapes(4, 128)
    projection_rows[:] = pypto.cast(folded, pypto.DT_BF16)


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)

    partial_cpu = torch.randn(PARTIAL_SHAPE, dtype=torch.bfloat16)
    lse_cpu = torch.randn(LSE_SHAPE, dtype=torch.float32) * 3.0
    lse_cpu[0::4, -1] = -math.inf
    lse_cpu[1::4, 1:] = -math.inf
    lse_cpu[2::4, 0] = -math.inf
    lse_cpu[3::4, :] += 80.0

    partial = partial_cpu.npu()
    lse = lse_cpu.npu()
    projection_pto = torch.empty(PROJECTION_SHAPE, dtype=torch.bfloat16).npu()
    projection_rows = projection_pto.view(FOLDED_SHAPE)

    def pto_fn():
        splitkv_dense_fold_projection_sink(partial, lse, projection_rows)

    def cann_fn():
        """等价 NPU 算子链，仅作 smoke 对照，不冒充生产原链。"""
        weights = torch.softmax(lse, dim=-1)
        scaled = partial.float() * weights.unsqueeze(-1)
        folded = scaled.sum(dim=1).to(torch.bfloat16)
        return folded.view(PROJECTION_SHAPE)

    def check_fn():
        """返回最大逐 token 相对无穷范数误差，只在捕获外调用。"""
        pto_fn()
        reference = cann_fn().float()
        actual = projection_pto.float()
        reference_norm = reference.abs().amax(dim=-1).clamp_min(1e-6)
        error_norm = (actual - reference).abs().amax(dim=-1)
        maxdiff = (error_norm / reference_norm).amax()
        torch.npu.synchronize()
        value = float(maxdiff.item())
        return value if math.isfinite(value) else math.inf

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    print(
        f"SMOKE_ONLY production_baseline=0 T={TOKENS} heads={HEADS} "
        f"split={SPLITS}",
        flush=True,
    )
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=TOL)
