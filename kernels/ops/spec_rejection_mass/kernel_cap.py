import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""spec_rejection_mass: FULL_DECODE_ONLY 下的校正分布行质量归约。

默认测 T=24；设置 SPEC_REJECTION_T=6 或 96 可测另两个静态档位。
输入是连续 FP32 概率，输出仅为 [T, 1] 的 FP32 行质量，不生成校正
分布矩阵，不接管接受判定、零质量回退或抽样。

129280 = 101 * 1280。第一层按词表分块，把减法和截零接到块归约上，
第二层只归约块质量。优化目标是避免 [T, V] 中间张量落 GM，而不是
减少 host launch 开销。是否融合以及是否获益须在目标镜像上实测。

T=24 仅在 CANN 捕获链实测 >=35 us 时进入方向筛选。计时与捕获
判定全部交给 cap_bench_lib；候选不另跑计时循环。
"""

import math
import os

import torch
import torch_npu
import pypto

import cap_bench_lib


T = int(os.environ.get("SPEC_REJECTION_T", "24"))
if T not in (6, 24, 96):
    raise ValueError("SPEC_REJECTION_T must be 6, 24, or 96")

V = 129280
BLOCK_WIDTH = 1280
BLOCKS_PER_ROW = V // BLOCK_WIDTH
FLAT_BLOCKS = T * BLOCKS_PER_ROW
TOL = 1e-6


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def rejection_mass_pto(
    target: pypto.Tensor((T, V), pypto.DT_FP32),
    draft: pypto.Tensor((T, V), pypto.DT_FP32),
    mass_out: pypto.Tensor((T, 1), pypto.DT_FP32),
):
    pypto.set_vec_tile_shapes(4, 1280)
    target_blocks = pypto.reshape(target, [FLAT_BLOCKS, BLOCK_WIDTH])
    draft_blocks = pypto.reshape(draft, [FLAT_BLOCKS, BLOCK_WIDTH])
    delta = pypto.sub(target_blocks, draft_blocks)
    twice_positive = pypto.add(delta, pypto.abs(delta))
    block_mass_x2 = pypto.sum(twice_positive, -1, True)

    pypto.set_vec_tile_shapes(4, 128)
    row_blocks = pypto.reshape(block_mass_x2, [T, BLOCKS_PER_ROW])
    row_mass_x2 = pypto.sum(row_blocks, -1, True)
    mass_out[:] = pypto.mul(row_mass_x2, 0.5)


def build():
    """在捕获前分配输入、输出和 CANN 中间缓冲区。"""
    torch.npu.set_device(0)
    torch.manual_seed(0)
    device = torch.device("npu:0")

    target = torch.rand((T, V), dtype=torch.float32, device=device)
    draft = torch.rand_like(target)
    target.div_(target.sum(dim=-1, keepdim=True))
    draft.div_(draft.sum(dim=-1, keepdim=True))

    draft[0].copy_(target[0])

    target[1, V // 2 :].zero_()
    draft[1, : V // 2].zero_()
    target[1].div_(target[1].sum())
    draft[1].div_(draft[1].sum())

    draft[2].lerp_(target[2], 1.0 - 2.0**-12)

    target[3].zero_()
    draft[3].zero_()
    target[3, BLOCK_WIDTH] = 1.0
    draft[3, BLOCK_WIDTH - 1] = 1.0

    target[4].zero_()
    draft[4].zero_()
    target[4, V - 1] = 1.0
    draft[4, 0] = 1.0

    mass_pto = torch.empty((T, 1), dtype=torch.float32, device=device)
    mass_ref = torch.empty_like(mass_pto)
    delta_ref = torch.empty_like(target)
    clipped_ref = torch.empty_like(target)

    def pto_fn():
        rejection_mass_pto(target, draft, mass_pto)

    def cann_fn():
        torch.sub(target, draft, out=delta_ref)
        torch.clamp_min(delta_ref, 0.0, out=clipped_ref)
        torch.sum(clipped_ref, dim=-1, keepdim=True, out=mass_ref)

    def check_fn():
        pto_fn()
        cann_fn()
        maxdiff = (mass_pto - mass_ref).abs().amax().item()
        return maxdiff if math.isfinite(maxdiff) else math.inf

    return pto_fn, cann_fn, check_fn


def main():
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=TOL)


if __name__ == "__main__":
    main()
