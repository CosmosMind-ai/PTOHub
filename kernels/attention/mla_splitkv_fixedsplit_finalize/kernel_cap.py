import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""mla_splitkv_fixedsplit_finalize：固定 split 的 NPUGraph 台架。

分别传 --tokens 24/96 和 --splits 4/8；默认 96/8。

ABI：R=T*64，D=512。
  partial[R,S,D]：连续 FP32，各 split 内已归一化，元素有限。
  lse[R,S]：连续 FP32，自然对数；有效值有限且 >= -1e20，空 split 为 -inf。
  out[R,D]：连续 BF16；全空行写零，不要求 producer 清零空 split 的 partial。

候选入口是 vllm-ascend 的 NPUModelRunner.execute_model 下游 MLA decode
收尾。实际调用点、slab ABI 和是否消费合并 LSE 仍需下游核对。本台架不读
页表，不修改 runner，也不把台架对照当成生产设备时间。
"""

import argparse
import math

import torch
import torch_npu
import pypto

import cap_bench_lib


HEADS = 64
VALUE_DIM = 512
EMPTY_LOGIT = -1.0e30
MAX_FLOOR = -1.0e25
TOL = 0.02


def make_finalize(rows, splits):
    """为一个静态 bucket 构造全张量收尾。"""

    @pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
    def finalize(
        partial: pypto.Tensor((rows, splits, VALUE_DIM), pypto.DT_FP32),
        lse: pypto.Tensor((rows, splits), pypto.DT_FP32),
        out: pypto.Tensor((rows, VALUE_DIM), pypto.DT_BF16),
    ):
        pypto.set_vec_tile_shapes(16, splits)
        logits = pypto.maximum(
            lse, pypto.full((rows, splits), EMPTY_LOGIT, pypto.DT_FP32)
        )
        row_max = pypto.maximum(
            pypto.amax(logits, 1, True),
            pypto.full((rows, 1), MAX_FLOOR, pypto.DT_FP32),
        )
        exponent = pypto.exp(pypto.sub(logits, row_max))
        mass = pypto.maximum(
            pypto.sum(exponent, 1, True),
            pypto.full((rows, 1), 1.0, pypto.DT_FP32),
        )
        weights = pypto.div(exponent, mass)

        pypto.set_vec_tile_shapes(2 * splits, 256)
        weighted = pypto.mul(
            pypto.reshape(partial, (rows * splits, VALUE_DIM)),
            pypto.reshape(weights, (rows * splits, 1)),
        )

        pypto.set_vec_tile_shapes(2, splits, 256)
        folded = pypto.sum(
            pypto.reshape(weighted, (rows, splits, VALUE_DIM)), 1, True
        )

        pypto.set_vec_tile_shapes(2, 256)
        out[:] = pypto.cast(
            pypto.reshape(folded, (rows, VALUE_DIM)), pypto.DT_BF16
        )

    return finalize


def make_inputs(rows, splits):
    rng = torch.Generator().manual_seed(0)
    pattern = torch.arange(rows) % (1 << splits)
    split_ids = torch.arange(splits)
    live = ((pattern[:, None] >> split_ids[None, :]) & 1).bool()

    lse = torch.randn(rows, splits, generator=rng) * 12.0
    lse[pattern == (1 << splits) - 1] = -1.0e4
    lse[pattern == 1] = -1.0e20
    lse.masked_fill_(~live, -torch.inf)

    partial = torch.randn(rows, splits, VALUE_DIM, generator=rng)
    return partial, lse, ~live.any(dim=1)


def make_oracle(partial, lse, empty_rows):
    """用原始 -inf ABI 计算独立的 CPU FP64 参考，不参与捕获。"""
    expected = torch.zeros(
        (partial.shape[0], VALUE_DIM), dtype=torch.bfloat16
    )
    for start in range(0, partial.shape[0], 64):
        block = slice(start, start + 64)
        active = ~empty_rows[block]
        if active.any():
            weights = torch.softmax(lse[block][active].double(), dim=1)
            values = partial[block][active].double()
            folded = (values * weights.unsqueeze(-1)).sum(dim=1)
            expected[block][active] = folded.to(torch.bfloat16)
    return expected


def relative_row_error(got, ref):
    got = got.float()
    ref = ref.float()
    error = (got - ref).abs().amax(dim=1)
    scale = ref.abs().amax(dim=1).clamp_min(1.0e-6)
    return (error / scale).amax().item()


def build(tokens=96, splits=8):
    if tokens not in (24, 96) or splits not in (4, 8):
        raise ValueError("supported buckets: tokens=(24, 96), splits=(4, 8)")

    torch.npu.set_device(0)
    device = torch.device("npu:0")
    rows = tokens * HEADS
    finalize = make_finalize(rows, splits)

    partial_cpu, lse_cpu, empty_rows = make_inputs(rows, splits)
    expected = make_oracle(partial_cpu, lse_cpu, empty_rows)
    partial = partial_cpu.to(device)
    lse = lse_cpu.to(device)

    out_pto = torch.empty((rows, VALUE_DIM), dtype=torch.bfloat16, device=device)
    out_cann = torch.empty_like(out_pto)
    row_max = torch.empty((rows, 1), dtype=torch.float32, device=device)
    exponent = torch.empty_like(lse)
    mass = torch.empty_like(row_max)
    weights = torch.empty_like(lse)
    weighted = torch.empty_like(partial)
    folded = torch.empty((rows, VALUE_DIM), dtype=torch.float32, device=device)
    weights_3d = weights.unsqueeze(-1)

    def pto_fn():
        finalize(partial, lse, out_pto)

    def cann_fn():
        torch.amax(lse, dim=1, keepdim=True, out=row_max)
        row_max.clamp_min_(MAX_FLOOR)
        torch.sub(lse, row_max, out=exponent)
        exponent.exp_()
        torch.sum(exponent, dim=1, keepdim=True, out=mass)
        mass.clamp_min_(1.0)
        torch.div(exponent, mass, out=weights)
        torch.mul(partial, weights_3d, out=weighted)
        torch.sum(weighted, dim=1, out=folded)
        out_cann.copy_(folded)

    def check_fn():
        pto_fn()
        cann_fn()
        torch.npu.synchronize()
        got = out_pto.cpu()
        ref = out_cann.cpu()

        if not torch.isfinite(got).all() or not torch.isfinite(ref).all():
            return math.inf
        if torch.count_nonzero(got[empty_rows]) or torch.count_nonzero(ref[empty_rows]):
            return math.inf
        if relative_row_error(ref, expected) >= TOL:
            return math.inf
        if relative_row_error(got, expected) >= TOL:
            return math.inf
        return relative_row_error(got, ref)

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, choices=(24, 96), default=96)
    parser.add_argument("--splits", type=int, choices=(4, 8), default=8)
    args = parser.parse_args()

    pto_fn, cann_fn, check_fn = build(args.tokens, args.splits)
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=TOL)
