import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""kernel_cap.py — FULL_DECODE_ONLY MLA split-capacity merge.

每进程测一个静态档，默认 T=24 / PTO S=4。用环境变量 MLA_CAPTURE_T
和 MLA_SPLIT_CAP 选择 {6,24,96} × {4,8} 中任一档；CANN 始终用 S=8。

生产 HBG 在 replay 前，用既有 batch 摘要中的生产端计划路数选择图键：
所有 token 的计划路数 <= 4 才选 S=4；混有 8 路则整批选 S=8。
图中的地址固定，不改页表、KV 索引、split 边界或 token 顺序。

实测前提：生产端能直接写所选容量的 partial/LSE ABI，且已有下述空路
约定。不允许先写 S=8 再做未计时的裁剪、拷贝或清零。若接入需要这些
操作，必须把它们纳入捕获对照。此脚本只测 merge，不测生产端。

CANN 对照是 torch_npu 上的固定 8 路 softmax → mul → sum 链，不冒充
镜像中未指定入口的原生融合算子。若线上对照不同，立项前须用实际链
复测。18 us 是待测目标；是否胜出由捕获后的设备时间决定。
"""

import math
import os

import torch
import torch_npu
import pypto

import cap_bench_lib


def graph_key(capture_tokens, max_planned_splits):
    """消费已有 host 摘要；不扫描设备张量或重新生成 split 计划。"""
    if capture_tokens not in (6, 24, 96):
        raise ValueError("MLA_CAPTURE_T must be 6, 24, or 96")
    if max_planned_splits not in (4, 8):
        raise ValueError("MLA_SPLIT_CAP must be 4 or 8")
    return capture_tokens, max_planned_splits


CAPTURE_T, PTO_CAP = graph_key(
    int(os.environ.get("MLA_CAPTURE_T", "24")),
    int(os.environ.get("MLA_SPLIT_CAP", "4")),
)
HEADS = 64
VALUE_WIDTH = 512
ROWS = CAPTURE_T * HEADS
PTO_SPLIT_ROWS = ROWS * PTO_CAP
CANN_CAP = 8
TOL = 2e-5


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def merge_pto(
    partial: pypto.Tensor((ROWS, PTO_CAP, VALUE_WIDTH), pypto.DT_FP32),
    lse: pypto.Tensor((ROWS, PTO_CAP), pypto.DT_FP32),
    output: pypto.Tensor((ROWS, VALUE_WIDTH), pypto.DT_FP32),
):
    pypto.set_vec_tile_shapes(32, PTO_CAP)
    prob = pypto.softmax(lse, -1)

    pypto.set_vec_tile_shapes(8, 512)
    partial_2d = pypto.reshape(partial, [PTO_SPLIT_ROWS, VALUE_WIDTH])
    prob_2d = pypto.reshape(prob, [PTO_SPLIT_ROWS, 1])
    weighted_2d = pypto.mul(partial_2d, prob_2d)
    weighted = pypto.reshape(weighted_2d, [ROWS, PTO_CAP, VALUE_WIDTH])

    pypto.set_vec_tile_shapes(2, PTO_CAP, 256)
    merged = pypto.sum(weighted, 1)

    pypto.set_vec_tile_shapes(4, 512)
    output[:] = pypto.reshape(merged, [ROWS, VALUE_WIDTH])


def make_fixture(seed):
    """构造同一逻辑批的两种原生布局，不做设备侧 pack。

    partial 是每路已归一化的 value，LSE 是 FP32 自然对数。
    row = token * 64 + head。空 split 写 (0, -inf)；全空 token
    的第一路写 (0, 0)，其余写 (0, -inf)，使输出为零且无 NaN。
    """
    rng = torch.Generator().manual_seed(seed)
    live_per_token = torch.full((CAPTURE_T,), PTO_CAP, dtype=torch.int64)
    live_per_token[1::3] = 4
    live_per_token[2::3] = 1 + seed % 3
    live_per_token[-1] = 0
    live_per_row = live_per_token.repeat_interleave(HEADS)

    compact_lse = torch.randn(ROWS, PTO_CAP, generator=rng) * 12.0
    compact_lse.add_(torch.randn(ROWS, 1, generator=rng) * 32.0)
    compact_partial = torch.randn(
        ROWS, PTO_CAP, VALUE_WIDTH, generator=rng, dtype=torch.float32
    )
    unused = torch.arange(PTO_CAP)[None, :] >= live_per_row[:, None]
    compact_partial.masked_fill_(unused[..., None], 0.0)
    compact_lse.masked_fill_(unused, -math.inf)
    compact_lse[live_per_row == 0, 0] = 0.0

    fixed_partial = torch.zeros(ROWS, CANN_CAP, VALUE_WIDTH, dtype=torch.float32)
    fixed_lse = torch.full((ROWS, CANN_CAP), -math.inf, dtype=torch.float32)
    fixed_partial[:, :PTO_CAP, :].copy_(compact_partial)
    fixed_lse[:, :PTO_CAP].copy_(compact_lse)
    return compact_partial, compact_lse, fixed_partial, fixed_lse


def build():
    torch.npu.set_device(0)
    partial_pto, lse_pto, partial_cann, lse_cann = tuple(
        tensor.npu() for tensor in make_fixture(seed=0)
    )
    output_pto = torch.empty((ROWS, VALUE_WIDTH), device="npu", dtype=torch.float32)
    output_cann = torch.empty_like(output_pto)
    weighted_cann = torch.empty_like(partial_cann)

    def pto_fn():
        merge_pto(partial_pto, lse_pto, output_pto)

    def cann_fn():
        prob = torch.softmax(lse_cann, dim=-1)
        torch.mul(partial_cann, prob.unsqueeze(-1), out=weighted_cann)
        torch.sum(weighted_cann, dim=1, out=output_cann)

    def check_fn():
        maxdiff = 0.0
        for seed in (0, 1):
            if seed:
                for dst, src in zip(
                    (partial_pto, lse_pto, partial_cann, lse_cann),
                    make_fixture(seed),
                ):
                    dst.copy_(src)
            output_pto.fill_(math.nan)
            output_cann.fill_(math.nan)
            pto_fn()
            cann_fn()
            actual = output_pto.cpu()
            expected = output_cann.cpu()
            diff = (actual - expected).abs().amax().item()
            if not math.isfinite(diff):
                return math.inf
            if torch.count_nonzero(actual[-HEADS:]).item() != 0:
                return math.inf
            if torch.count_nonzero(expected[-HEADS:]).item() != 0:
                return math.inf
            maxdiff = max(maxdiff, diff)
        return maxdiff

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=TOL)
