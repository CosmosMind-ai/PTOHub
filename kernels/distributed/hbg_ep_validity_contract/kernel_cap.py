import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""kernel_cap.py — FULL_DECODE_ONLY / hbg_ep_validity_contract

分别用 EP_CAPTURE_T=24 和 EP_CAPTURE_T=96 启动；每次只计一个静态档位。

收包 ABI：第 1+6*t+k 行是 token t 的第 k 个返回槽，payload 已按既有
EP 契约包含路由权重。第 0 行是 HBG 持久零行，不交给通信写入。valid 是
收包方发布的同代 int32 0/1 张量。两者均须在本节点执行前 ready。

PTO 只在槽索引上应用 mask：无效槽改读零行，而非用 0 乘可能含 NaN 的
旧 payload。不压缩槽、不依赖有效槽个数，也不逐步清空接收区。
"""
import os

import torch
import torch_npu
import pypto

import cap_bench_lib


TOKENS = int(os.environ.get("EP_CAPTURE_T", "24"))
if TOKENS not in (24, 96):
    raise ValueError("EP_CAPTURE_T must be 24 or 96")

TOPK = 6
HIDDEN = 5120
SLOTS = TOKENS * TOPK
TABLE_ROWS = SLOTS + 1


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def ep_fold_residual(
    table: pypto.Tensor((TABLE_ROWS, HIDDEN), pypto.DT_BF16),
    slot_ids: pypto.Tensor((SLOTS,), pypto.DT_INT32),
    valid: pypto.Tensor((SLOTS,), pypto.DT_INT32),
    residual: pypto.Tensor((TOKENS, HIDDEN), pypto.DT_BF16),
    output: pypto.Tensor((TOKENS, HIDDEN), pypto.DT_BF16),
):
    pypto.set_vec_tile_shapes(48)
    read_ids = pypto.mul(slot_ids, valid)

    pypto.set_vec_tile_shapes(6, 512)
    rows = pypto.index_select(table, 0, read_ids)
    grouped = pypto.reshape(rows, [TOKENS, TOPK, HIDDEN])

    pypto.set_vec_tile_shapes(1, 6, 512)
    folded = pypto.sum(pypto.cast(grouped, pypto.DT_FP32), 1)

    pypto.set_vec_tile_shapes(4, 512)
    branch = pypto.reshape(folded, [TOKENS, HIDDEN])
    joined = pypto.add(branch, pypto.cast(residual, pypto.DT_FP32))
    output[:] = pypto.cast(joined, pypto.DT_BF16)


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)
    device = torch.device("npu:0")

    table = torch.randn(TABLE_ROWS, HIDDEN, dtype=torch.bfloat16, device=device)
    table[0].zero_()
    slot_ids = torch.arange(1, TABLE_ROWS, dtype=torch.int32, device=device)
    valid = torch.empty(SLOTS, dtype=torch.int32, device=device)
    residual = torch.randn(TOKENS, HIDDEN, dtype=torch.bfloat16, device=device)
    out_pto = torch.empty_like(residual)
    out_cann = torch.empty_like(residual)

    payload = table[1:].view(TOKENS, TOPK, HIDDEN)
    valid_view = valid.view(TOKENS, TOPK, 1)
    mask = torch.empty_like(valid_view, dtype=torch.bool)
    zero = torch.zeros((), dtype=table.dtype, device=device)
    selected = torch.empty_like(payload)
    reduced = torch.empty_like(residual, dtype=torch.float32)

    pattern = torch.rand(TOKENS, TOPK) < 0.7
    pattern[0].fill_(False)
    pattern[1].fill_(True)
    pattern[2] = torch.tensor([True, False, False, True, False, True])
    mixed = pattern.flatten().to(device=device, dtype=torch.int32)
    valid.copy_(mixed)

    def pto_fn():
        ep_fold_residual(table, slot_ids, valid, residual, out_pto)

    def cann_fn():
        torch.ne(valid_view, 0, out=mask)
        torch.where(mask, payload, zero, out=selected)
        torch.sum(selected, dim=1, dtype=torch.float32, out=reduced)
        torch.add(reduced, residual, out=out_cann)

    def compare():
        pto_fn()
        cann_fn()
        return (out_pto.float() - out_cann.float()).abs().amax()

    def check_fn():
        saved = table[1:2].clone()
        table[1:2].fill_(float("nan"))
        valid.copy_(mixed)
        mixed_error = compare()

        table[1:2].copy_(saved)
        valid.fill_(1)
        full_error = compare()
        valid.zero_()
        empty_error = compare()

        valid.copy_(mixed)
        error = torch.maximum(mixed_error, torch.maximum(full_error, empty_error))
        torch.npu.synchronize()
        return error.item()

    return pto_fn, cann_fn, check_fn


def main():
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=0.03125)


if __name__ == "__main__":
    main()
