import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""mla_splitkv_empty_plane_exact: standalone synthetic NPUGraph bench.

默认 T=6、split=2；用 MLA_T 和 MLA_SPLITS 选择其他静态档位。
输入是连续的已归一化 BF16 partial、FP32 自然对数 LSE 和 FP32 0/1 valid。
本文件不做 paged gather，不修改生产代码，不需要生产绑定。

候选生产锚点仍是 AscendMLAImpl.forward 中 mla_splitkv_lse_pack
之后的独立 merge。未取得 trace，不计生产分段和，不作保留决策。
生产复测时：独立 merge 分段和 >=12 us 才入筛；全空语义一致、
maxdiff <2% 且同 session replay 改善 >0.3% 才保留。
"""

import math
import os

import torch
import torch_npu
import pypto

import cap_bench_lib


TOKENS = int(os.environ.get("MLA_T", "6"))
SPLITS = int(os.environ.get("MLA_SPLITS", "2"))
HEADS = 64
VALUE_DIM = 512
MASK_MAGNITUDE = 1.0e20
TOL = 0.02

if TOKENS not in (6, 24, 96) or SPLITS not in (2, 4, 8):
    raise SystemExit("MLA_T 必须为 6/24/96；MLA_SPLITS 必须为 2/4/8")

ROWS = TOKENS * HEADS
FLAT_ROWS = ROWS * SPLITS


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def merge_p(
    partial: pypto.Tensor((ROWS, SPLITS, VALUE_DIM), pypto.DT_BF16),
    lse: pypto.Tensor((ROWS, SPLITS), pypto.DT_FP32),
    valid: pypto.Tensor((ROWS, SPLITS), pypto.DT_FP32),
    output: pypto.Tensor((ROWS, VALUE_DIM), pypto.DT_BF16),
):
    pypto.set_vec_tile_shapes(32, SPLITS)
    mask_bias = pypto.mul(pypto.sub(valid, 1.0), MASK_MAGNITUDE)
    masked_lse = pypto.add(pypto.mul(lse, valid), mask_bias)
    live = pypto.reshape(pypto.amax(valid, -1), (ROWS, 1))
    scores = pypto.mul(masked_lse, live)
    weights = pypto.mul(pypto.softmax(scores, -1), valid)

    pypto.set_vec_tile_shapes(8, 128)
    values = pypto.cast(
        pypto.reshape(partial, (FLAT_ROWS, VALUE_DIM)), pypto.DT_FP32
    )
    weighted = pypto.mul(values, pypto.reshape(weights, (FLAT_ROWS, 1)))

    pypto.set_vec_tile_shapes(2, SPLITS, 128)
    reduced = pypto.sum(
        pypto.reshape(weighted, (ROWS, SPLITS, VALUE_DIM)), 1
    )

    pypto.set_vec_tile_shapes(8, 128)
    context = pypto.reshape(reduced, (ROWS, VALUE_DIM))
    output[:] = pypto.cast(pypto.add(context, 0.0), pypto.DT_BF16)


def build():
    """返回一次调用的 PTO/参考链闭包和捕获外的数值检查闭包。

    有效 LSE 限在 [-1e4, 1e4]；无效槽允许非零有限 LSE/partial。
    混合行的无效 logit 与有效最大值相差足够大，FP32 exp 下溢到零。
    全空行先把 logit 置零，softmax 后再清零权重，避免空行 NaN。
    最大向量 tile 为 2*8*128 个元素；按 16 个 FP32 tile 缓冲
    估算为 128 KiB，实际 UB 分配仍以编译器报告为准。
    """
    torch.npu.set_device(0)
    device = torch.device("npu:0")
    rng = torch.Generator(device="cpu").manual_seed(0)

    row_kind = torch.arange(ROWS).reshape(ROWS, 1) % 6
    split_index = torch.arange(SPLITS).reshape(1, SPLITS)
    single_index = (torch.arange(ROWS).reshape(ROWS, 1) // 6) % SPLITS

    valid_cpu = (
        ((row_kind == 1) & (split_index == single_index))
        | (row_kind == 2)
        | ((row_kind == 3) & (split_index % 2 == 0))
        | (row_kind == 4)
        | (row_kind == 5)
    )
    lse_cpu = torch.randn((ROWS, SPLITS), generator=rng) * 4.0
    lse_cpu = torch.where(row_kind == 2, 2.0 + split_index * 1.0e-4, lse_cpu)
    lse_cpu = torch.where(row_kind == 4, 80.0 - split_index * 80.0, lse_cpu)
    lse_cpu = lse_cpu.masked_fill(~valid_cpu, 512.0)

    partial_cpu = torch.randn((ROWS, SPLITS, VALUE_DIM), generator=rng)
    partial_cpu = partial_cpu.masked_fill(~valid_cpu.unsqueeze(-1), -3.0)

    partial = partial_cpu.to(dtype=torch.bfloat16).to(device)
    lse = lse_cpu.to(device)
    valid = valid_cpu.to(dtype=torch.float32).to(device)
    out_pto = torch.empty((ROWS, VALUE_DIM), dtype=torch.bfloat16, device=device)
    empty_rows = ~valid_cpu.any(dim=-1)

    def pto_fn():
        merge_p(partial, lse, valid, out_pto)

    def cann_fn():
        active = valid != 0.0
        has_split = active.any(dim=-1, keepdim=True)
        masked = lse.masked_fill(~active, float("-inf"))
        scores = torch.where(has_split, masked, 0.0)
        weights = torch.softmax(scores, dim=-1).masked_fill(~active, 0.0)
        context = (partial.float() * weights.unsqueeze(-1)).sum(dim=1)
        return (context + 0.0).to(torch.bfloat16)

    def check_fn():
        """maxdiff 是各非空行的相对 L-inf 误差的最大值。"""
        pto_fn()
        ref = cann_fn()
        torch.npu.synchronize()

        actual_cpu = out_pto.cpu().float()
        ref_cpu = ref.cpu().float()
        if not torch.isfinite(actual_cpu).all().item():
            return math.inf
        if not torch.isfinite(ref_cpu).all().item():
            return math.inf

        actual_empty = actual_cpu[empty_rows]
        ref_empty = ref_cpu[empty_rows]
        if (
            (actual_empty != 0.0).any().item()
            or torch.signbit(actual_empty).any().item()
            or (ref_empty != 0.0).any().item()
            or torch.signbit(ref_empty).any().item()
        ):
            return math.inf

        actual_live = actual_cpu[~empty_rows]
        ref_live = ref_cpu[~empty_rows]
        error = (actual_live - ref_live).abs().amax(dim=-1)
        scale = ref_live.abs().amax(dim=-1).clamp_min(1.0e-6)
        return (error / scale).max().item()

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    print(
        f"SYNTHETIC_ONLY T={TOKENS} heads={HEADS} splits={SPLITS} "
        "baseline=torch_npu_reference production_merge_verified=0",
        flush=True,
    )
    cap_bench_lib.verdict(
        pto_fn, cann_fn, maxdiff, tol=math.nextafter(TOL, 0.0)
    )
