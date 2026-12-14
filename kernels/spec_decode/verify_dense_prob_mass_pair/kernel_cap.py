import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""verify_dense_prob_mass_pair — FULL_DECODE_ONLY 双质量统计候选。

运行：python kernel_cap.py --rows 24 或 python kernel_cap.py --rows 96。
每次只测一个静态档位，由 cap_bench_lib.verdict 输出 CAP_BENCH。

输入为生产词表上的连续 FP32 概率块，输出为两个持久 FP32 [T, 1] 张量：
    positive_mass = sum(max(target_prob - draft_prob, 0), dim=-1)
    target_mass   = sum(target_prob, dim=-1)

接入 spec_rejection_mass 时，双统计只替换质量计算；原有零质量分支
及后续处理不变。组件不归一化、不加 epsilon、不选 token。

PTO 在同一 JIT 内按 101 个 1280 列块做双归约，再沿块维归并。
不向调用方写出词表大小的中间张量；两路是否共享实际 GM 读流取决于
编译器 lowering，不能从 JIT 调用次数推断。40 us 仅为待测筛选线；
胜负以同档位、同形状的 capture replay 实测为准。
"""

import argparse
import math

import torch
import torch_npu
import pypto

import cap_bench_lib


VOCAB = 129280
ROWS_24 = 24
ROWS_96 = 96
CHUNK_COLS = 1280
CHUNKS = 101
TOL = 2e-6


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def verify_dense_prob_mass_pair_24(
    draft_prob: pypto.Tensor((ROWS_24, VOCAB), pypto.DT_FP32),
    target_prob: pypto.Tensor((ROWS_24, VOCAB), pypto.DT_FP32),
    positive_mass: pypto.Tensor((ROWS_24, 1), pypto.DT_FP32),
    target_mass: pypto.Tensor((ROWS_24, 1), pypto.DT_FP32),
):
    pypto.set_vec_tile_shapes(4, 1280)
    draft_chunks = pypto.reshape(draft_prob, [2424, 1280])
    target_chunks = pypto.reshape(target_prob, [2424, 1280])
    delta = pypto.sub(target_chunks, draft_chunks)
    positive = pypto.mul(pypto.add(delta, pypto.abs(delta)), 0.5)

    positive_parts = pypto.sum(positive, -1, True)
    target_parts = pypto.sum(target_chunks, -1, True)
    positive_mass[:] = pypto.sum(pypto.reshape(positive_parts, [24, 101]), -1, True)
    target_mass[:] = pypto.sum(pypto.reshape(target_parts, [24, 101]), -1, True)


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def verify_dense_prob_mass_pair_96(
    draft_prob: pypto.Tensor((ROWS_96, VOCAB), pypto.DT_FP32),
    target_prob: pypto.Tensor((ROWS_96, VOCAB), pypto.DT_FP32),
    positive_mass: pypto.Tensor((ROWS_96, 1), pypto.DT_FP32),
    target_mass: pypto.Tensor((ROWS_96, 1), pypto.DT_FP32),
):
    pypto.set_vec_tile_shapes(4, 1280)
    draft_chunks = pypto.reshape(draft_prob, [9696, 1280])
    target_chunks = pypto.reshape(target_prob, [9696, 1280])
    delta = pypto.sub(target_chunks, draft_chunks)
    positive = pypto.mul(pypto.add(delta, pypto.abs(delta)), 0.5)

    positive_parts = pypto.sum(positive, -1, True)
    target_parts = pypto.sum(target_chunks, -1, True)
    positive_mass[:] = pypto.sum(pypto.reshape(positive_parts, [96, 101]), -1, True)
    target_mass[:] = pypto.sum(pypto.reshape(target_parts, [96, 101]), -1, True)


def build(rows=ROWS_24):
    """准备持久缓冲；每个计时闭包只执行一次设备侧统计。"""
    kernels = {
        ROWS_24: verify_dense_prob_mass_pair_24,
        ROWS_96: verify_dense_prob_mass_pair_96,
    }
    kernel = kernels[rows]

    torch.npu.set_device(0)
    torch.manual_seed(0)
    device = torch.device("npu:0")
    draft_prob = torch.rand((rows, VOCAB), dtype=torch.float32, device=device)
    target_prob = torch.rand_like(draft_prob)
    draft_prob.div_(draft_prob.sum(dim=-1, keepdim=True))
    target_prob.div_(target_prob.sum(dim=-1, keepdim=True))

    def seed_boundary_rows():
        """覆盖同分布、双零、仅 target 为零、仅 draft 为零和词表尾微小正差。"""
        target_prob[0].copy_(draft_prob[0])
        draft_prob[1].zero_()
        target_prob[1].zero_()
        target_prob[2].zero_()
        draft_prob[3].zero_()

        draft_prob[4].zero_()
        target_prob[4].zero_()
        tiny_mass = 2.0 ** -24
        draft_prob[4, 0] = tiny_mass
        draft_prob[4, VOCAB - 1] = 1.0 - tiny_mass
        target_prob[4, VOCAB - 1] = 1.0

    seed_boundary_rows()

    pto_positive = torch.empty((rows, 1), dtype=torch.float32, device=device)
    pto_target = torch.empty_like(pto_positive)
    cann_positive = torch.empty_like(pto_positive)
    cann_target = torch.empty_like(pto_positive)
    cann_delta = torch.empty_like(target_prob)

    def pto_fn():
        kernel(draft_prob, target_prob, pto_positive, pto_target)

    def cann_fn():
        torch.sub(target_prob, draft_prob, out=cann_delta)
        cann_delta.clamp_min_(0.0)
        torch.sum(cann_delta, dim=-1, keepdim=True, out=cann_positive)
        torch.sum(target_prob, dim=-1, keepdim=True, out=cann_target)

    def check_fn():
        pto_fn()
        cann_fn()

        positive_diff = (pto_positive - cann_positive).abs().max()
        target_diff = (pto_target - cann_target).abs().max()
        zero_mismatch = (
            ((pto_positive == 0.0) != (cann_positive == 0.0)).any()
            | ((pto_target == 0.0) != (cann_target == 0.0)).any()
        )
        worst_diff = torch.maximum(positive_diff, target_diff)

        torch.npu.synchronize()
        maxdiff = worst_diff.item()
        if zero_mismatch.item() or not math.isfinite(maxdiff):
            return float("inf")
        return maxdiff

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, choices=(ROWS_24, ROWS_96), default=ROWS_24)
    args = parser.parse_args()

    pto_fn, cann_fn, check_fn = build(args.rows)
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=TOL)
