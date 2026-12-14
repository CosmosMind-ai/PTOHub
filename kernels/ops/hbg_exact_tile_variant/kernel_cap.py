import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""kernel_cap.py — FULL_DECODE_ONLY 层间 [T,5120] 精确行数交接。

每个进程捕获一档：HBG_CAPTURE_T=6/24/96/192，默认 24。
模型边界为 BF16 残差加法，交接后有两个独立读者：残差支路和逐通道缩放支路。
两条路径运行相同的读者；计时覆盖生产者、交接以及两个读者的持久输出。

对照假设原图按 16 行对齐，且非整块时确实物化 Pad、行掩码和 Slice。
16 是待用生产 trace 核实的布局参数，不是由 capture size 推出的事实。
96/192 在此布局下是负对照，不人为添加 Pad、Mask 或 Slice。
仅当原图物化得到核实、两侧数值通过、capturable=1 且 replay 净省至少
12 us 时立项；微基准本身不证明生产收益。
"""
import os

import torch
import torch_npu
import pypto

import cap_bench_lib


ROWS = int(os.environ.get("HBG_CAPTURE_T", "24"))
if ROWS not in (6, 24, 96, 192):
    raise ValueError("HBG_CAPTURE_T must be 6, 24, 96, or 192")

HIDDEN = 5120
ROW_ALIGNMENT = 16
PAD_ROWS = (-ROWS) % ROW_ALIGNMENT
PADDED_ROWS = ROWS + PAD_ROWS
TILE_ROWS = 6 if ROWS == 6 else 8


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def exact_residual(
    activation: pypto.Tensor((ROWS, HIDDEN), pypto.DT_BF16),
    residual: pypto.Tensor((ROWS, HIDDEN), pypto.DT_BF16),
    handoff: pypto.Tensor((ROWS, HIDDEN), pypto.DT_BF16),
):
    pypto.set_vec_tile_shapes(TILE_ROWS, 640)
    handoff[:] = pypto.add(activation, residual)


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)
    options = {"device": "npu:0", "dtype": torch.bfloat16}

    activation = torch.randn((ROWS, HIDDEN), **options)
    residual = torch.randn_like(activation)
    skip = torch.randn_like(activation)
    channel_gain = torch.randn((1, HIDDEN), **options)

    pto_edge = torch.empty_like(activation)
    cann_edge = torch.empty_like(activation)
    pto_skip = torch.empty_like(activation)
    cann_skip = torch.empty_like(activation)
    pto_scaled = torch.empty_like(activation)
    cann_scaled = torch.empty_like(activation)

    def consume(edge, skip_out, scaled_out):
        torch.add(edge, skip, out=skip_out)
        torch.mul(edge, channel_gain, out=scaled_out)

    def pto_fn():
        exact_residual(activation, residual, pto_edge)
        consume(pto_edge, pto_skip, pto_scaled)

    if PAD_ROWS:
        produced = torch.empty_like(activation)
        padded = torch.empty((PADDED_ROWS, HIDDEN), **options)
        masked = torch.empty_like(padded)
        row_ids = torch.arange(
            PADDED_ROWS, device=activation.device, dtype=torch.int32
        ).reshape(PADDED_ROWS, 1)
        structural_mask = (row_ids < ROWS).to(activation.dtype)
        masked_prefix = masked.narrow(0, 0, ROWS)

        def cann_fn():
            torch.add(activation, residual, out=produced)
            torch.ops.aten.constant_pad_nd.out(
                produced, [0, 0, 0, PAD_ROWS], 0, out=padded
            )
            torch.mul(padded, structural_mask, out=masked)
            cann_edge.copy_(masked_prefix)
            consume(cann_edge, cann_skip, cann_scaled)

    else:
        def cann_fn():
            torch.add(activation, residual, out=cann_edge)
            consume(cann_edge, cann_skip, cann_scaled)

    def check_fn():
        pto_fn()
        cann_fn()
        errors = torch.stack((
            (pto_edge.float() - cann_edge.float()).abs().amax(),
            (pto_skip.float() - cann_skip.float()).abs().amax(),
            (pto_scaled.float() - cann_scaled.float()).abs().amax(),
        ))
        return errors.amax().item()

    return pto_fn, cann_fn, check_fn


def main():
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=1e-7)


if __name__ == "__main__":
    main()
