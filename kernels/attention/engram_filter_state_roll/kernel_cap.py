import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""engram_filter_state_roll — FULL_DECODE_ONLY 捕获候选。

调用边界：本步 x[T,C] 与逐行 keep[T,1] 已在设备上连续存放。
keep=0 表示在接纳本步 x 前清除该行旧历史；本步 x 仍进入窗口。
计时包含状态更新及更新后的卷积首读，不包含 x 的上游生产。

题面未给实际卷积宽度。本候选专门化 W=4，C 默认 5120；上线前须
核对实际 Engram 的 W、C、状态 dtype 和累加语义，不用此原型替代核对。

每个进程选择一个静态 capture 档：
    ENGRAM_ROWS=6   python kernel_cap.py
    ENGRAM_ROWS=24  python kernel_cap.py
    ENGRAM_ROWS=96  python kernel_cap.py
    ENGRAM_ROWS=192 python kernel_cap.py

同一档另跑 ENGRAM_MEASURE=move python kernel_cap.py，以隔离原状态
slice/cat/copy。两个模式的 CAP_BENCH 时间均为完整 W 步，除以 W
才是 us/步。move 只用于确认原 CANN 搬运 >=10 us/步，不能替代
cycle 的胜负；cycle 必须 capturable=1 且 pto_us < cann_us。

生产绑定为 W 个单步图变体，同流依序 replay。这里将 W 个变体的
设备工作按相同顺序捕获为一个周期，不在捕获回调内嵌套 replay。
本文件未提供实机结果；合入前还须核对生产 reader 与实际图族的回放。
"""

import os

import torch
import torch_npu
import pypto

import cap_bench_lib


ROWS = int(os.environ.get("ENGRAM_ROWS", "192"))
CHANNELS = 5120
WINDOW = 4
MEASURE = os.environ.get("ENGRAM_MEASURE", "cycle")

if ROWS not in (6, 24, 96, 192):
    raise ValueError("ENGRAM_ROWS must be one of 6, 24, 96, 192")
if MEASURE not in ("cycle", "move"):
    raise ValueError("ENGRAM_MEASURE must be cycle or move")


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def read_window(
    oldest: pypto.Tensor((ROWS, CHANNELS), pypto.DT_BF16),
    older: pypto.Tensor((ROWS, CHANNELS), pypto.DT_BF16),
    previous: pypto.Tensor((ROWS, CHANNELS), pypto.DT_BF16),
    newest: pypto.Tensor((ROWS, CHANNELS), pypto.DT_BF16),
    keep_older: pypto.Tensor((ROWS, 1), pypto.DT_BF16),
    keep_previous: pypto.Tensor((ROWS, 1), pypto.DT_BF16),
    keep_newest: pypto.Tensor((ROWS, 1), pypto.DT_BF16),
    weight_oldest: pypto.Tensor((1, CHANNELS), pypto.DT_FP32),
    weight_older: pypto.Tensor((1, CHANNELS), pypto.DT_FP32),
    weight_previous: pypto.Tensor((1, CHANNELS), pypto.DT_FP32),
    weight_newest: pypto.Tensor((1, CHANNELS), pypto.DT_FP32),
    out: pypto.Tensor((ROWS, CHANNELS), pypto.DT_FP32),
):
    pypto.set_vec_tile_shapes(2, 512)
    valid_previous = pypto.cast(keep_newest, pypto.DT_FP32)
    valid_older = pypto.mul(
        valid_previous, pypto.cast(keep_previous, pypto.DT_FP32)
    )
    valid_oldest = pypto.mul(
        valid_older, pypto.cast(keep_older, pypto.DT_FP32)
    )

    sample_oldest = pypto.mul(pypto.cast(oldest, pypto.DT_FP32), valid_oldest)
    sample_older = pypto.mul(pypto.cast(older, pypto.DT_FP32), valid_older)
    sample_previous = pypto.mul(
        pypto.cast(previous, pypto.DT_FP32), valid_previous
    )
    sample_newest = pypto.cast(newest, pypto.DT_FP32)

    accum = pypto.add(
        pypto.mul(sample_oldest, weight_oldest),
        pypto.mul(sample_older, weight_older),
    )
    accum = pypto.add(accum, pypto.mul(sample_previous, weight_previous))
    out[:] = pypto.add(accum, pypto.mul(sample_newest, weight_newest))


def build():
    """返回两个完整周期回调及一个在捕获外执行的对拍回调。"""
    torch.npu.set_device(0)
    torch.manual_seed(0)
    device = torch.device("npu:0")
    state_dtype = torch.bfloat16
    with_reader = MEASURE == "cycle"

    initial = torch.randn(
        (ROWS, WINDOW, CHANNELS), device=device, dtype=state_dtype
    )
    dense_state = initial.clone()
    ring_state = tuple(
        initial.select(1, index).contiguous() for index in range(WINDOW)
    )
    ring_keep = tuple(
        torch.ones((ROWS, 1), device=device, dtype=state_dtype)
        for _ in range(WINDOW)
    )

    inputs = tuple(
        torch.randn((ROWS, CHANNELS), device=device, dtype=state_dtype)
        for _ in range(WINDOW)
    )
    keeps = tuple(torch.empty_like(ring_keep[0]) for _ in range(WINDOW))
    row_ids = torch.arange(ROWS, device=device, dtype=torch.int32)

    cat_buffer = torch.empty_like(dense_state)
    dense_tail = dense_state[:, 1:, :]
    cat_prefix = cat_buffer[:, :-1, :]
    input_columns = tuple(sample.unsqueeze(1) for sample in inputs)
    keep_columns = tuple(keep.unsqueeze(1) for keep in keeps)
    cat_args = tuple((dense_tail, column) for column in input_columns)

    dense_weight = 0.25 * torch.randn(
        (1, WINDOW, CHANNELS), device=device, dtype=torch.float32
    )
    tap_weights = tuple(dense_weight.select(1, index) for index in range(WINDOW))
    weighted = torch.empty_like(dense_state, dtype=torch.float32)
    pto_out = tuple(
        torch.empty((ROWS, CHANNELS), device=device, dtype=torch.float32)
        for _ in range(WINDOW)
    )
    cann_out = tuple(torch.empty_like(out) for out in pto_out)

    def set_inputs_for_check(cycle):
        """仅构造测试输入，不预算任何历史掩码或卷积结果。"""
        for phase, (sample, keep) in enumerate(zip(inputs, keeps)):
            sample.normal_()
            step = cycle * WINDOW + phase
            staggered_reset = (row_ids + step).remainder(5) == 0
            consecutive_reset = (row_ids == 0) & ((step % WINDOW) < 2)
            keep.copy_((~(staggered_reset | consecutive_reset)).unsqueeze(1))

    def bind_phase(phase):
        oldest = (phase + 1) % WINDOW
        older = (phase + 2) % WINDOW
        previous = (phase + 3) % WINDOW

        write_plane = ring_state[phase]
        write_keep = ring_keep[phase]
        sample = inputs[phase]
        keep = keeps[phase]
        reader_args = (
            ring_state[oldest],
            ring_state[older],
            ring_state[previous],
            write_plane,
            ring_keep[older],
            ring_keep[previous],
            write_keep,
            *tap_weights,
            pto_out[phase],
        )
        append_args = cat_args[phase]
        keep_column = keep_columns[phase]
        ref_out = cann_out[phase]

        def ring_move():
            write_plane.copy_(sample)

        def cann_move():
            torch.cat(append_args, dim=1, out=cat_buffer)
            dense_state.copy_(cat_buffer)

        def ring_step():
            write_plane.copy_(sample)
            write_keep.copy_(keep)
            read_window(*reader_args)

        def cann_step():
            torch.cat(append_args, dim=1, out=cat_buffer)
            cat_prefix.mul_(keep_column)
            dense_state.copy_(cat_buffer)
            torch.mul(dense_state, dense_weight, out=weighted)
            torch.sum(weighted, dim=1, out=ref_out)

        if with_reader:
            return ring_step, cann_step
        return ring_move, cann_move

    phase_pairs = tuple(bind_phase(phase) for phase in range(WINDOW))
    pto_steps, cann_steps = zip(*phase_pairs)

    def pto_fn():
        for step in pto_steps:
            step()

    def cann_fn():
        for step in cann_steps:
            step()

    def check_fn():
        dense_state.copy_(initial)
        for index, plane in enumerate(ring_state):
            plane.copy_(initial.select(1, index))
        for keep in ring_keep:
            keep.fill_(1)

        maxdiff = torch.zeros((), device=device, dtype=torch.float32)
        for cycle in range(3):
            set_inputs_for_check(cycle)
            for phase, (pto_step, cann_step) in enumerate(phase_pairs):
                pto_step()
                cann_step()
                if with_reader:
                    diff = (pto_out[phase] - cann_out[phase]).abs().amax()
                    maxdiff = torch.maximum(maxdiff, diff)

                valid = torch.ones_like(ring_keep[phase])
                for lag in range(WINDOW):
                    index = (phase - lag) % WINDOW
                    logical = ring_state[index]
                    if with_reader:
                        logical = logical * valid
                        valid = valid * ring_keep[index]
                    expected = dense_state.select(1, WINDOW - 1 - lag)
                    diff = (logical.float() - expected.float()).abs().amax()
                    maxdiff = torch.maximum(maxdiff, diff)

        return torch.nan_to_num(maxdiff, nan=float("inf")).item()

    set_inputs_for_check(0)
    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(
        pto_fn, cann_fn, maxdiff, tol=1e-4 if MEASURE == "cycle" else 0.0
    )
