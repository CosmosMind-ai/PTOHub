import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""expert_count_to_wire_offsets: rank-major counts -> packet-local descriptors."""

import os

import torch
import torch_npu
import pypto

import cap_bench_lib


EXPERTS = 384
TOPK = 6
EP = int(os.environ.get("PTO_EP", "8"))
CAPTURE_T = int(os.environ.get("PTO_CAPTURE_T", "192"))
WIRE_STRIDE = int(os.environ.get("PTO_WIRE_STRIDE", "5124"))
RX_ALIGN = int(os.environ.get("PTO_RX_ALIGN", "256"))

if EP not in (8, 16):
    raise ValueError("PTO_EP must be 8 or 16")
if CAPTURE_T not in (6, 12, 24, 48, 96, 192):
    raise ValueError("Unsupported decode capture bucket")
if WIRE_STRIDE <= 0 or RX_ALIGN <= 0:
    raise ValueError("Stride and alignment must be positive")

LOCAL_EXPERTS = EXPERTS // EP
MAX_ROUTES = CAPTURE_T * TOPK
MAX_BYTES = MAX_ROUTES * WIRE_STRIDE
MAX_END = ((MAX_BYTES + RX_ALIGN - 1) // RX_ALIGN) * RX_ALIGN
if MAX_ROUTES > 2048 or MAX_END > 2**31 - 1:
    raise ValueError("Counts or output descriptors exceed their exact range")

ROWS = 8
WIDTH = EXPERTS // ROWS
GROUPS = EP // ROWS
OUT_WIDTH = 64
TOTAL_STOP = WIDTH + GROUPS
TABLE_ROWS = MAX_ROUTES + 1


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def expert_count_to_wire_offsets(
    counts: pypto.Tensor((EP, LOCAL_EXPERTS), pypto.DT_INT32),
    mask: pypto.Tensor((WIDTH, OUT_WIDTH), pypto.DT_FP16),
    byte_table: pypto.Tensor((TABLE_ROWS, 2), pypto.DT_INT32),
    expert_start: pypto.Tensor((EP, LOCAL_EXPERTS), pypto.DT_INT32),
    send_bytes: pypto.Tensor((EP, 1), pypto.DT_INT32),
    dst_recv_end: pypto.Tensor((EP, 1), pypto.DT_INT32),
):
    pypto.set_cube_tile_shapes([16, 16], [128, 128], [128, 128], False)
    pypto.set_vec_tile_shapes(8, 64)

    rows = pypto.reshape(pypto.cast(counts, pypto.DT_FP16), [ROWS, WIDTH])
    result = pypto.matmul(rows, mask, pypto.DT_FP32)
    starts = pypto.cast(result[:, 0:WIDTH], pypto.DT_INT32)
    totals = pypto.cast(result[:, WIDTH:TOTAL_STOP], pypto.DT_INT32)
    indices = pypto.reshape(totals, [EP])
    fields = pypto.index_select(byte_table, 0, indices)

    expert_start[:] = pypto.reshape(starts, [EP, LOCAL_EXPERTS])
    send_bytes[:] = fields[:, 0:1]
    dst_recv_end[:] = fields[:, 1:2]


def build():
    torch.npu.set_device(0)
    device = torch.device("npu:0")
    count_shape = (EP, LOCAL_EXPERTS)

    lane = torch.arange(WIDTH)
    group = lane // LOCAL_EXPERTS
    mask_cpu = torch.zeros((WIDTH, OUT_WIDTH), dtype=torch.float16)
    mask_cpu[:, :WIDTH] = (
        (group[:, None] == group[None, :]) & (lane[:, None] < lane[None, :])
    )
    mask_cpu[:, WIDTH:TOTAL_STOP] = group[:, None] == torch.arange(GROUPS)
    mask = mask_cpu.to(device)

    wire = torch.arange(TABLE_ROWS, dtype=torch.int64) * WIRE_STRIDE
    aligned = ((wire + RX_ALIGN - 1) // RX_ALIGN) * RX_ALIGN
    byte_table = torch.stack((wire, aligned), dim=1).to(
        device=device, dtype=torch.int32
    )

    generator = torch.Generator().manual_seed(729)
    routes = torch.randint(EXPERTS, (MAX_ROUTES,), generator=generator)
    fixture = torch.bincount(routes, minlength=EXPERTS).reshape(count_shape)
    fixture = fixture.to(device=device, dtype=torch.int32)
    counts = fixture.clone()

    expert_start = torch.empty_like(counts)
    send_bytes = torch.empty((EP, 1), device=device, dtype=torch.int32)
    dst_recv_end = torch.empty_like(send_bytes)

    def pto_fn():
        expert_count_to_wire_offsets(
            counts, mask, byte_table, expert_start, send_bytes, dst_recv_end
        )

    def cann_fn():
        wide = counts.to(torch.int64)
        inclusive = torch.cumsum(wide, dim=1)
        starts = (inclusive - wide).to(torch.int32)
        total = wide.reshape(EP, LOCAL_EXPERTS).sum(dim=1, keepdim=True)
        payload = total * WIRE_STRIDE
        end = ((payload + RX_ALIGN - 1) // RX_ALIGN) * RX_ALIGN
        return starts, payload.to(torch.int32), end.to(torch.int32)

    def check_fn():
        zeros = torch.zeros_like(fixture)
        concentrated = torch.zeros(count_shape, dtype=torch.int32)
        concentrated[0, -1] = MAX_ROUTES
        split = torch.zeros(count_shape, dtype=torch.int32)
        split[0, 0] = 1
        split[1, -1] = MAX_ROUTES - 1

        worst = 0
        for sample in (zeros, concentrated.to(device), split.to(device), fixture):
            counts.copy_(sample)
            expert_start.fill_(-1)
            send_bytes.fill_(-1)
            dst_recv_end.fill_(-1)
            pto_fn()
            reference = cann_fn()
            errors = [
                (actual.long() - expected.long()).abs().max()
                for actual, expected in zip(
                    (expert_start, send_bytes, dst_recv_end), reference
                )
            ]
            difference = torch.stack(errors).max()
            torch.npu.synchronize()
            worst = max(worst, int(difference.item()))
        return worst

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=0.5)
