import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""FULL_DECODE_ONLY / shortconv_reset_boundary.

24 个连续 slot，每个 slot 一个当前 token。使用三 tap、逐通道、
无 bias 的 causal shortconv，历史按 oldest-first 存储。
历史表第 0 行是持久零行；第 1..24 行是原位历史。
两侧都不写回历史或提交 epoch。
"""

import math

import torch
import torch_npu
import pypto

import cap_bench_lib


T, H = 24, 5120
HISTORY_WIDTH = 2 * H
TABLE_ROWS = T + 1


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def shortconv_reset_boundary(
    history: pypto.Tensor((TABLE_ROWS, HISTORY_WIDTH), pypto.DT_BF16),
    current: pypto.Tensor((T, H), pypto.DT_BF16),
    saved_epoch: pypto.Tensor((T, 1), pypto.DT_INT32),
    live_epoch: pypto.Tensor((T, 1), pypto.DT_INT32),
    slot_row: pypto.Tensor((T, 1), pypto.DT_FP32),
    weight_old: pypto.Tensor((1, H), pypto.DT_FP32),
    weight_recent: pypto.Tensor((1, H), pypto.DT_FP32),
    weight_current: pypto.Tensor((1, H), pypto.DT_FP32),
    output: pypto.Tensor((T, H), pypto.DT_BF16),
):
    pypto.set_vec_tile_shapes(4, 512)
    delta = pypto.cast(pypto.sub(saved_epoch, live_epoch), pypto.DT_FP32)
    margin = pypto.add(pypto.mul(pypto.abs(delta), -1.0), 1.0)
    keep = pypto.mul(pypto.add(margin, pypto.abs(margin)), 0.5)
    row = pypto.cast(pypto.mul(slot_row, keep), pypto.DT_INT32)

    selected = pypto.index_select(history, 0, pypto.reshape(row, [T]))
    old = pypto.cast(selected[:, 0:H], pypto.DT_FP32)
    recent = pypto.cast(selected[:, H:HISTORY_WIDTH], pypto.DT_FP32)
    partial = pypto.add(
        pypto.mul(old, weight_old),
        pypto.mul(recent, weight_recent),
    )
    result = pypto.add(
        partial,
        pypto.mul(pypto.cast(current, pypto.DT_FP32), weight_current),
    )
    output[:] = pypto.cast(result, pypto.DT_BF16)


def build_case():
    """额外暴露 prepare_ref，供单独测量混合换代的窗准备耗时。"""
    torch.npu.set_device(0)
    torch.manual_seed(0)
    device = torch.device("npu:0")
    bf16 = torch.bfloat16

    history = torch.randn(TABLE_ROWS, HISTORY_WIDTH, dtype=bf16, device=device)
    history[0].zero_()
    current = torch.randn(T, H, dtype=bf16, device=device)
    weights = torch.randn(3, H, dtype=torch.float32, device=device) * 0.25
    weight_old, weight_recent, weight_current = weights.split(1, dim=0)

    slots = torch.arange(T, dtype=torch.int32, device=device).reshape(T, 1)
    slot_row = (slots + 1).float()
    saved_epoch = slots + 33554432
    mixed_epoch = saved_epoch + (slots % 3 == 1).int()
    live_epoch = mixed_epoch.clone()

    history_view = history[1:].view(T, 2, H)
    current_view = current.view(T, 1, H)
    weight_view = weights.view(1, 3, H)
    keep = torch.empty(T, 1, dtype=torch.bool, device=device)
    keep_view = keep.view(T, 1, 1)
    zero = torch.zeros((), dtype=bf16, device=device)

    cleared = torch.empty_like(history_view)
    window = torch.empty(T, 3, H, dtype=bf16, device=device)
    products = torch.empty(T, 3, H, dtype=torch.float32, device=device)
    output_ref_fp32 = torch.empty(T, H, dtype=torch.float32, device=device)
    output_pto = torch.empty_like(current)

    def pto_fn():
        shortconv_reset_boundary(
            history,
            current,
            saved_epoch,
            live_epoch,
            slot_row,
            weight_old,
            weight_recent,
            weight_current,
            output_pto,
        )

    def prepare_ref():
        torch.eq(saved_epoch, live_epoch, out=keep)
        torch.where(keep_view, history_view, zero, out=cleared)
        torch.cat((cleared, current_view), dim=1, out=window)

    def cann_fn():
        prepare_ref()
        torch.mul(window, weight_view, out=products)
        torch.sum(products, dim=1, dtype=torch.float32, out=output_ref_fp32)
        return output_ref_fp32.to(dtype=bf16)

    def check_fn():
        original = history[2].clone()
        errors = []

        def compare():
            pto_fn()
            output_ref = cann_fn()
            errors.append((output_pto.float() - output_ref.float()).abs().amax())

        try:
            live_epoch.copy_(saved_epoch)
            compare()

            live_epoch.copy_(saved_epoch + 1)
            compare()

            live_epoch.copy_(mixed_epoch)
            history[2, :H].fill_(float("nan"))
            history[2, H:].fill_(float("inf"))
            compare()
        finally:
            history[2].copy_(original)
            live_epoch.copy_(mixed_epoch)

        maxdiff = torch.stack(errors).amax().item()
        return maxdiff if math.isfinite(maxdiff) else float("inf")

    return pto_fn, cann_fn, check_fn, prepare_ref


def build():
    pto_fn, cann_fn, check_fn, _ = build_case()
    return pto_fn, cann_fn, check_fn


def main():
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=0.016)


if __name__ == "__main__":
    main()
