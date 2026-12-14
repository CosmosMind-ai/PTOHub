import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""kernel_cap.py — pto_tenant_ingress_fairshare.

CAP_T=24 python kernel_cap.py
CAP_T=96 python kernel_cap.py

输入是 DMA 已发布且在本次 replay 内不可变的设备 bank。
ready 是从各租户 head 开始连续可用且兼容当前 decode graph 的条数。
按 (FIFO 偏移, 租户 ID) 顺序取前 T 条，每租户最多 min(ready, credit) 条。
不足 T 时输出 dummy 行；grants 供下游按 bank lease 一次性提交。

本微基准只测设备仲裁和描述符读取，不发起 DMA、不提交 head/credit，
也不执行模型首步；CAP_BENCH 的 replay 时间不是端到端 p95。
"""

import os

import torch
import torch_npu
import pypto

import cap_bench_lib


T = int(os.environ.get("CAP_T", "96"))
if T not in (24, 96):
    raise ValueError("CAP_T must be 24 or 96")

TENANTS = 8
DEPTH = 2 * T
RING_ROWS = 1 + TENANTS * DEPTH
WORDS = 8
LANES = T * TENANTS


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def fairshare(
    ring: pypto.Tensor((RING_ROWS, WORDS), pypto.DT_INT32),
    head: pypto.Tensor((1, TENANTS), pypto.DT_FP32),
    ready: pypto.Tensor((1, TENANTS), pypto.DT_FP32),
    credit: pypto.Tensor((1, TENANTS), pypto.DT_FP32),
    slot_col: pypto.Tensor((T, 1), pypto.DT_FP32),
    slot_grid: pypto.Tensor((T, T), pypto.DT_FP32),
    repeat_rows: pypto.Tensor((LANES,), pypto.DT_INT32),
    prefix_mask: pypto.Tensor((LANES, TENANTS), pypto.DT_FP32),
    ring_base: pypto.Tensor((T, TENANTS), pypto.DT_FP32),
    out_rows: pypto.Tensor((T, WORDS), pypto.DT_INT32),
    out_grants: pypto.Tensor((TENANTS,), pypto.DT_INT32),
):
    pypto.set_vec_tile_shapes(8, 128)

    limits = pypto.mul(
        pypto.sub(pypto.add(ready, credit), pypto.abs(pypto.sub(ready, credit))),
        0.5,
    )
    round_delta = pypto.sub(limits, slot_col)
    prior = pypto.mul(
        pypto.sub(pypto.add(limits, slot_col), pypto.abs(round_delta)), 0.5
    )
    before = pypto.reshape(pypto.sum(prior, -1), [T, 1])

    dist = pypto.sub(slot_grid, before)
    reached = pypto.mul(
        pypto.add(
            pypto.sub(pypto.abs(pypto.add(dist, 1.0)), pypto.abs(dist)), 1.0
        ),
        0.5,
    )
    chosen_round = pypto.reshape(
        pypto.sub(pypto.sum(reached, 0), 1.0), [T, 1]
    )

    room = pypto.sub(limits, chosen_round)
    remaining = pypto.mul(pypto.add(room, pypto.abs(room)), 0.5)
    chosen_before = pypto.reshape(
        pypto.sum(pypto.sub(limits, remaining), -1), [T, 1]
    )
    ordinal = pypto.add(pypto.sub(slot_col, chosen_before), 1.0)
    active = pypto.mul(
        pypto.add(
            pypto.sub(pypto.abs(room), pypto.abs(pypto.sub(room, 1.0))), 1.0
        ),
        0.5,
    )
    prefix = pypto.reshape(
        pypto.sum(
            pypto.mul(pypto.index_select(active, 0, repeat_rows), prefix_mask),
            -1,
        ),
        [T, TENANTS],
    )
    gap = pypto.abs(pypto.sub(prefix, ordinal))
    same_rank = pypto.mul(
        pypto.add(pypto.sub(pypto.abs(pypto.sub(gap, 1.0)), gap), 1.0),
        0.5,
    )
    picked = pypto.mul(active, same_rank)

    pos = pypto.add(head, chosen_round)
    wrap_dist = pypto.sub(pos, float(DEPTH))
    wrap = pypto.mul(
        pypto.add(
            pypto.sub(
                pypto.abs(pypto.add(wrap_dist, 1.0)), pypto.abs(wrap_dist)
            ),
            1.0,
        ),
        0.5,
    )
    phys = pypto.add(ring_base, pypto.sub(pos, pypto.mul(wrap, float(DEPTH))))
    row_num = pypto.sum(pypto.mul(picked, phys), -1)
    row_ids = pypto.cast(pypto.cast(row_num, pypto.DT_FP16), pypto.DT_INT32)
    out_rows[:] = pypto.index_select(ring, 0, row_ids)
    out_grants[:] = pypto.cast(
        pypto.cast(pypto.sum(picked, 0), pypto.DT_FP16), pypto.DT_INT32
    )


def build():
    torch.npu.set_device(0)

    ring_cpu = torch.arange(RING_ROWS * WORDS, dtype=torch.int32).reshape(
        RING_ROWS, WORDS
    )
    ring_cpu.mul_(104729).add_(-1700000000)
    ring_cpu[1:, 0] = 1
    ring_cpu[0].zero_()
    ring = ring_cpu.npu()

    tenants_cpu = torch.arange(TENANTS, dtype=torch.int32)
    slots_cpu = torch.arange(T, dtype=torch.float32)
    slot_col = slots_cpu.reshape(T, 1).npu()
    slot_row = slot_col.reshape(1, T)
    slot_grid = slots_cpu.reshape(1, T).repeat(T, 1).npu()
    repeat_rows = torch.arange(T, dtype=torch.int32).repeat_interleave(
        TENANTS
    ).npu()
    prefix_mask = (
        tenants_cpu.reshape(1, TENANTS) <= tenants_cpu.reshape(TENANTS, 1)
    ).float().repeat(T, 1).npu()
    base_cpu = (1 + tenants_cpu * DEPTH).float().reshape(1, TENANTS)
    base = base_cpu.npu()
    ring_base = base_cpu.repeat(T, 1).npu()

    head = torch.empty((1, TENANTS), dtype=torch.float32, device="npu")
    ready = torch.empty_like(head)
    credit = torch.empty_like(head)
    pto_rows = torch.empty((T, WORDS), dtype=torch.int32, device="npu")
    pto_grants = torch.empty((TENANTS,), dtype=torch.int32, device="npu")

    heads = (DEPTH - 1, DEPTH - 2, 0, DEPTH - 3, 7, 3, DEPTH - 1, 11)
    empty = (heads, (T,) * TENANTS, (0,) * TENANTS)
    sparse = (
        heads,
        (4, 0, 2, 0, 0, 0, 1, 0),
        (3, 2, 0, 1, 4, 0, 1, 1),
    )
    last_round_empty = (
        heads,
        (T - 1, 0, 0, 0, 0, 0, 0, 0),
        (T,) * TENANTS,
    )
    burst = (
        heads,
        (0, T, T, T // 2, 1, T, T // 2, T),
        (T, 0, 2, T // 4, T, T // 2, 3, T // 2),
    )

    def load_bank(case):
        for target, values in zip((head, ready, credit), case):
            source = torch.tensor(values, dtype=torch.float32).reshape(1, TENANTS)
            target.copy_(source)

    def pto_fn():
        fairshare(
            ring, head, ready, credit, slot_col, slot_grid,
            repeat_rows, prefix_mask, ring_base, pto_rows, pto_grants,
        )

    def cann_fn():
        limits = torch.minimum(ready, credit)
        before = torch.minimum(limits, slot_col).sum(dim=1, keepdim=True)
        chosen_round = (
            (slot_row >= before).sum(dim=0, dtype=torch.float32) - 1.0
        ).reshape(T, 1)
        ordinal = slot_col - torch.minimum(
            limits, chosen_round
        ).sum(dim=1, keepdim=True) + 1.0
        active = (chosen_round < limits).to(torch.float32)
        prefix = active.cumsum(dim=1)
        picked = active * (prefix == ordinal).to(torch.float32)

        pos = head + chosen_round
        phys = base + pos - (pos >= DEPTH).to(torch.float32) * DEPTH
        row_ids = (picked * phys).sum(dim=1).to(torch.int32)
        rows = torch.index_select(ring, 0, row_ids)
        grants = picked.sum(dim=0).to(torch.int32)
        return rows, grants

    def cpu_oracle(case):
        cpu_heads, cpu_ready, cpu_credit = case
        limits = tuple(map(min, cpu_ready, cpu_credit))
        grants = [0] * TENANTS
        rows = []
        for offset in range(T):
            for tenant, limit in enumerate(limits):
                if len(rows) == T:
                    break
                if offset < limit:
                    pos = (cpu_heads[tenant] + offset) % DEPTH
                    rows.append(1 + tenant * DEPTH + pos)
                    grants[tenant] += 1
            if len(rows) == T:
                break
        assert len(rows) == min(T, sum(limits))
        rows += [0] * (T - len(rows))
        return ring_cpu[rows], torch.tensor(grants, dtype=torch.int32)

    def check_fn():
        maxdiff = 0
        for case in (empty, sparse, last_round_empty, burst):
            load_bank(case)
            pto_fn()
            cann_rows, cann_grants = cann_fn()
            expected_rows, expected_grants = cpu_oracle(case)
            for pto, cann, expected in (
                (pto_rows, cann_rows, expected_rows),
                (pto_grants, cann_grants, expected_grants),
            ):
                pto_cpu = pto.cpu().to(torch.int64)
                cann_cpu = cann.cpu().to(torch.int64)
                expected = expected.to(torch.int64)
                maxdiff = max(
                    maxdiff,
                    (pto_cpu - cann_cpu).abs().max().item(),
                    (pto_cpu - expected).abs().max().item(),
                    (cann_cpu - expected).abs().max().item(),
                )
        return float(maxdiff)

    load_bank(burst)
    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=0.5)
