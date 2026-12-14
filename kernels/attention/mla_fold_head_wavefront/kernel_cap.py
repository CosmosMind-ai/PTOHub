import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""kernel_cap.py — FULL_DECODE_ONLY / mla_fold_head_wavefront

输入 ABI：已就绪、连续的 partial[head, token, split, 512] 和
lse[head, token, split]，不在 build() 中重排生产输入。partial 是各 split
已归一化的局部结果；LSE 为自然对数，每个 head/token 至少有一个有效 split。
输出 ABI：连续 FP16 projection_input[token, 64 * 512]。

默认预筛 T=96、S=8。可在启动前用 MLA_T=24/96/192、MLA_SPLITS=4/8
选择静态特化。40 us 是默认档同形状 CANN replay 的待测门槛，不是实测值。
"""
import os

import torch
import torch_npu
import pypto

import cap_bench_lib


TOKENS = int(os.environ.get("MLA_T", "96"))
SPLITS = int(os.environ.get("MLA_SPLITS", "8"))
if TOKENS not in (24, 96, 192) or SPLITS not in (4, 8):
    raise ValueError("Expected MLA_T=24/96/192 and MLA_SPLITS=4/8")

HEADS = 64
WIDTH = 512
GROUP_HEADS = 16
GROUPS = HEADS // GROUP_HEADS
ROWS = GROUP_HEADS * TOKENS
ALL_ROWS = HEADS * TOKENS


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def fold_group(
    partial: pypto.Tensor((ROWS * SPLITS, WIDTH), pypto.DT_FP16),
    lse: pypto.Tensor((ROWS, SPLITS), pypto.DT_FP32),
    folded: pypto.Tensor((ROWS, WIDTH), pypto.DT_FP16),
):
    pypto.set_vec_tile_shapes(16, SPLITS)
    weights = pypto.softmax(lse, -1)
    scales = pypto.reshape(weights, (ROWS * SPLITS, 1))

    pypto.set_vec_tile_shapes(SPLITS, 256)
    values = pypto.cast(partial, pypto.DT_FP32)
    weighted = pypto.mul(values, scales)

    pypto.set_vec_tile_shapes(1, SPLITS, 256)
    lanes = pypto.reshape(weighted, (ROWS, SPLITS, WIDTH))
    reduced = pypto.sum(lanes, 1)

    pypto.set_vec_tile_shapes(4, 256)
    folded[:] = pypto.cast(pypto.reshape(reduced, (ROWS, WIDTH)), pypto.DT_FP16)


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)
    device = torch.device("npu:0")

    partial = torch.randn(
        HEADS, TOKENS, SPLITS, WIDTH, dtype=torch.float16, device=device
    )
    lse = torch.randn(HEADS, TOKENS, SPLITS, dtype=torch.float32, device=device)
    lse[:, ::7, -1] = -float("inf")

    pto_output = torch.empty(
        TOKENS, HEADS * WIDTH, dtype=torch.float16, device=device
    )
    cann_output = torch.empty_like(pto_output)
    scratch = torch.empty(
        HEADS, TOKENS, WIDTH, dtype=torch.float16, device=device
    )

    partial_groups = partial.view(GROUPS, ROWS * SPLITS, WIDTH).unbind()
    lse_groups = lse.view(GROUPS, ROWS, SPLITS).unbind()
    fold_targets = scratch.view(GROUPS, ROWS, WIDTH).unbind()
    pack_sources = scratch.transpose(0, 1).split(GROUP_HEADS, dim=1)
    pack_targets = pto_output.view(TOKENS, HEADS, WIDTH).split(GROUP_HEADS, dim=1)

    pack_stream = torch.npu.Stream()
    ready = tuple(torch.npu.Event() for _ in range(GROUPS))
    joined = torch.npu.Event()

    ref_logits = lse.view(ALL_ROWS, SPLITS)
    ref_partial = partial.view(ALL_ROWS, SPLITS, WIDTH)
    ref_target = cann_output.view(TOKENS, HEADS, WIDTH)
    ref_weights = torch.empty_like(ref_logits)
    ref_values = torch.empty(
        ALL_ROWS, SPLITS, WIDTH, dtype=torch.float32, device=device
    )
    ref_folded = torch.empty(ALL_ROWS, 1, WIDTH, dtype=torch.float32, device=device)
    ref_pack_source = ref_folded.view(HEADS, TOKENS, WIDTH).transpose(0, 1)

    def pto_fn():
        fold_stream = torch.npu.current_stream()
        for group in range(GROUPS):
            fold_group(partial_groups[group], lse_groups[group], fold_targets[group])
            ready[group].record(fold_stream)
            with torch.npu.stream(pack_stream):
                pack_stream.wait_event(ready[group])
                pack_targets[group].copy_(pack_sources[group])
        joined.record(pack_stream)
        fold_stream.wait_event(joined)

    def cann_fn():
        torch.softmax(ref_logits, dim=-1, out=ref_weights)
        ref_values.copy_(ref_partial)
        torch.bmm(
            ref_weights.view(ALL_ROWS, 1, SPLITS), ref_values, out=ref_folded
        )
        ref_target.copy_(ref_pack_source)

    def check_fn():
        pto_output.fill_(float("nan"))
        cann_output.fill_(float("nan"))
        pto_fn()
        cann_fn()
        error = (pto_output.float() - cann_output.float()).abs().amax()
        torch.npu.synchronize()
        return error.item()

    return pto_fn, cann_fn, check_fn


def main():
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=0.004)


if __name__ == "__main__":
    main()
