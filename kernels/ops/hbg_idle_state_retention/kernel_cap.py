import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""kernel_cap.py — hbg_idle_state_retention, FULL_DECODE_ONLY.

固定容量 192，hidden 5120。自包含对拍使用三 tap、两历史面的短卷积；
接生产时须核对实际 tap、累加顺序和输出 dtype。

源 bank 的三面依次是 [最旧历史, 最新历史, 本步输入]。PTO 由设备 mask
直接生成两个历史面的源行号，一次 gather 写到另一 bank 的持久历史区。
空槽选择原历史行，不做浮点混合；仍是稠密写回，不声称消除了空槽 DMA。

生产 ABI：本步输入由调用方直接写入源 bank 的尾面。若生产必须额外
pack/copy 才能满足这个布局，该成本必须计入生产整步 replay。两套
固定地址的图按 A→B、B→A 交替使用，不在 replay 中改地址或原地 gather。
计时闭包测一个完整单步的固定方向；check_fn 串联两个方向验证状态递推。

HBG_ACTIVE_ROWS=6（默认）或 24；分别运行，以 CAP_BENCH 的设备 replay
时间判定。目标是两档均 capturable 且 cann_us - pto_us >= 5。
"""

import os

import torch
import torch_npu
import pypto

import cap_bench_lib


T = 192
H = 5120
STATE_ROWS = 2 * T
TABLE_ROWS = 3 * T
TOL = 0.015625


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def shortconv_retain_p(
    source: pypto.Tensor((TABLE_ROWS, H), pypto.DT_BF16),
    oldest: pypto.Tensor((T, H), pypto.DT_BF16),
    latest: pypto.Tensor((T, H), pypto.DT_BF16),
    current: pypto.Tensor((T, H), pypto.DT_BF16),
    live: pypto.Tensor((1, T), pypto.DT_UINT8),
    base_rows: pypto.Tensor((2, T), pypto.DT_FP16),
    tap_oldest: pypto.Tensor((1, H), pypto.DT_FP32),
    tap_latest: pypto.Tensor((1, H), pypto.DT_FP32),
    tap_current: pypto.Tensor((1, H), pypto.DT_FP32),
    conv_out: pypto.Tensor((T, H), pypto.DT_BF16),
    history_out: pypto.Tensor((STATE_ROWS, H), pypto.DT_BF16),
):
    pypto.set_vec_tile_shapes(4, 1280)

    oldest_term = pypto.mul(pypto.cast(oldest, pypto.DT_FP32), tap_oldest)
    latest_term = pypto.mul(pypto.cast(latest, pypto.DT_FP32), tap_latest)
    current_term = pypto.mul(pypto.cast(current, pypto.DT_FP32), tap_current)
    accum = pypto.add(pypto.add(oldest_term, latest_term), current_term)
    conv_out[:] = pypto.cast(accum, pypto.DT_BF16)

    row_offset = pypto.mul(pypto.cast(live, pypto.DT_FP16), 192.0)
    rows = pypto.add(base_rows, row_offset)
    ids = pypto.reshape(pypto.cast(rows, pypto.DT_INT32), (STATE_ROWS,))
    history_out[:] = pypto.index_select(source, 0, ids)


def build():
    active_rows = int(os.environ.get("HBG_ACTIVE_ROWS", "6"))
    if active_rows not in (6, 24):
        raise ValueError("HBG_ACTIVE_ROWS must be 6 or 24")

    torch.npu.set_device(0)
    device = torch.device("npu:0")
    generator = torch.Generator().manual_seed(0)
    slot_order = torch.randperm(T, generator=generator)

    def make_mask(slots):
        mask = torch.zeros((1, T), dtype=torch.uint8)
        mask[0, slots] = 1
        return mask.to(device)

    timed_mask = make_mask(slot_order[:active_rows])
    live = torch.empty_like(timed_mask)
    live_where = live.view(torch.bool).reshape(1, T, 1)
    base_rows = torch.arange(STATE_ROWS, dtype=torch.float16).reshape(2, T)
    base_rows = base_rows.to(device)

    taps = tuple(
        (torch.randint(-8, 9, (1, H), generator=generator).float() / 16.0)
        .to(device)
        for _ in range(3)
    )
    seed_cpu = torch.randn(TABLE_ROWS, H, generator=generator).bfloat16()
    seed_cpu[:STATE_ROWS, 0] = -0.0
    seed = seed_cpu.to(device)
    timed_current = seed[STATE_ROWS:]

    pto_banks = tuple(torch.empty_like(seed) for _ in range(2))
    cann_banks = tuple(torch.empty_like(seed) for _ in range(2))
    pto_out = torch.empty((T, H), dtype=torch.bfloat16, device=device)
    cann_out = torch.empty_like(pto_out)
    where_tmp = torch.empty((2, T, H), dtype=torch.bfloat16, device=device)

    def bind_pto(source, target):
        oldest, latest, current = source.view(3, T, H).unbind(0)
        history_out = target[:STATE_ROWS]

        def step():
            shortconv_retain_p(
                source, oldest, latest, current, live, base_rows,
                taps[0], taps[1], taps[2], pto_out, history_out,
            )

        return step

    def bind_cann(source, target):
        oldest, latest, current = source.view(3, T, H).unbind(0)
        old_history = source[:STATE_ROWS].view(2, T, H)
        next_history = source[T:].view(2, T, H)
        history_out = target[:STATE_ROWS].view(2, T, H)

        def step():
            accum = torch.mul(oldest.float(), taps[0])
            accum = torch.addcmul(accum, latest.float(), taps[1])
            accum = torch.addcmul(accum, current.float(), taps[2])
            cann_out.copy_(accum)
            torch.where(live_where, next_history, old_history, out=where_tmp)
            history_out.copy_(where_tmp)

        return step

    pto_steps = (
        bind_pto(pto_banks[0], pto_banks[1]),
        bind_pto(pto_banks[1], pto_banks[0]),
    )
    cann_steps = (
        bind_cann(cann_banks[0], cann_banks[1]),
        bind_cann(cann_banks[1], cann_banks[0]),
    )

    def reset():
        live.copy_(timed_mask)
        for banks in (pto_banks, cann_banks):
            for bank in banks:
                bank.copy_(seed)

    def pto_fn():
        pto_steps[0]()

    def cann_fn():
        cann_steps[0]()

    def check_fn():
        reset()
        maxdiff = 0.0
        schedule = (
            slot_order[:6],
            slot_order[64:88],
            slot_order[128:134],
            slot_order[:24],
            slot_order[:6],
        )
        try:
            for step_index, slots in enumerate(schedule):
                source_idx = step_index % 2
                target_idx = 1 - source_idx
                live.copy_(make_mask(slots))
                step_current = timed_current if step_index == 0 else (
                    torch.randn(T, H, generator=generator)
                    .bfloat16()
                    .to(device)
                )
                pto_banks[source_idx][STATE_ROWS:].copy_(step_current)
                cann_banks[source_idx][STATE_ROWS:].copy_(step_current)

                pto_steps[source_idx]()
                cann_steps[source_idx]()

                pto_bits = pto_banks[target_idx][:STATE_ROWS].cpu().view(torch.int16)
                cann_bits = cann_banks[target_idx][:STATE_ROWS].cpu().view(torch.int16)
                if not torch.equal(pto_bits, cann_bits):
                    return float("inf")

                diff = (pto_out.float() - cann_out.float()).abs().amax().item()
                if not (diff < float("inf")):
                    return float("inf")
                maxdiff = max(maxdiff, diff)

            return maxdiff
        finally:
            reset()

    reset()
    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=TOL)
