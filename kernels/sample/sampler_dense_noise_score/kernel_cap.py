import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""NPUGraph 微基准：BF16 logits -> FP32 全词表 softmax -> 除以固定噪声。

SAMPLER_CAPTURE_T 默认 192，可指定 6–192 内的实际采样行数。
SAMPLER_VOCAB_SIZE 默认沿用上一版的 129280，须与生产 logits 末维一致。
每个进程只测试一组静态形状。此脚本不验证生产挂点，也不修改生产 RNG。
"""

import math
import os

import torch
import torch_npu
import pypto

import cap_bench_lib


TOKEN_ROWS = int(os.environ.get("SAMPLER_CAPTURE_T", "192"))
VOCAB_SIZE = int(os.environ.get("SAMPLER_VOCAB_SIZE", "129280"))
REL_TOL = 0.02

if not 6 <= TOKEN_ROWS <= 192:
    raise ValueError("SAMPLER_CAPTURE_T 必须在 [6, 192] 内")
if VOCAB_SIZE <= 0:
    raise ValueError("SAMPLER_VOCAB_SIZE 必须为正数")


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def pto_score_into(
    logits: pypto.Tensor((TOKEN_ROWS, VOCAB_SIZE), pypto.DT_BF16),
    noise: pypto.Tensor((TOKEN_ROWS, VOCAB_SIZE), pypto.DT_FP32),
    score: pypto.Tensor((TOKEN_ROWS, VOCAB_SIZE), pypto.DT_FP32),
):
    """1×1024 是向量 tile，不是 softmax 归约范围。"""
    pypto.set_vec_tile_shapes(1, 1024)
    logits_fp32 = pypto.cast(logits, pypto.DT_FP32)
    probabilities = pypto.softmax(logits_fp32, -1)
    score[:] = pypto.div(probabilities, noise)


def build():
    torch.npu.set_device(0)
    shape = (TOKEN_ROWS, VOCAB_SIZE)
    fixture_rng = torch.Generator(device="cpu").manual_seed(0)

    logits = torch.randn(shape, dtype=torch.float32, generator=fixture_rng)
    logits = logits.to(dtype=torch.bfloat16).npu()
    noise = torch.empty(shape, dtype=torch.float32, device="cpu")
    noise.exponential_(1.0, generator=fixture_rng)
    noise = noise.npu()
    pto_score = torch.empty_like(noise)

    def pto_fn():
        pto_score_into(logits, noise, pto_score)

    def cann_fn():
        logits_fp32 = logits.float()
        probabilities = torch.softmax(logits_fp32, dim=-1)
        return probabilities.div_(noise)

    def check_fn():
        """捕获外检查；token ID 或非有限值类别不一致时返回 inf。"""
        pto_fn()
        ref_score = cann_fn()

        same_ids = pto_score.argmax(dim=-1).eq(ref_score.argmax(dim=-1)).all()
        pto_finite = torch.isfinite(pto_score)
        ref_finite = torch.isfinite(ref_score)
        both_finite = pto_finite & ref_finite
        same_kind = (
            both_finite
            | (torch.isnan(pto_score) & torch.isnan(ref_score))
            | (~pto_finite & ~ref_finite & pto_score.eq(ref_score))
        )

        finite_pto = torch.where(both_finite, pto_score, 0.0)
        finite_ref = torch.where(both_finite, ref_score, 0.0)
        abs_diff = (finite_pto - finite_ref).abs()
        ref_abs = finite_ref.abs()
        ref_is_zero = ref_abs.eq(0.0)
        denominator = torch.where(ref_is_zero, 1.0, ref_abs)
        rel_error = abs_diff / denominator
        rel_error = torch.where(
            ref_is_zero & abs_diff.ne(0.0), float("inf"), rel_error
        )
        maxdiff = rel_error.amax()
        return torch.where(same_ids & same_kind.all(), maxdiff, float("inf")).item()

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(
        pto_fn, cann_fn, maxdiff, tol=math.nextafter(REL_TOL, 0.0)
    )
