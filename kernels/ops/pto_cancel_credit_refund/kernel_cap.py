import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""kernel_cap.py — PTO ingress credit refund, T=192.

输入是提交 owner 封存的单个 ring bank。owner 将取消判定、封存和
提交串行化；封存后的取消走已提交路径，不再修改此 bank。输入发布、
本核写出和 decode 读取须按流或事件排序，读者完成前不得重用 bank。

本核不改已提交图，也不修改共享计数器。下游须按
(bank epoch, lane, generation) 对退款回执去重；重复 replay 不产生
额外信用。READY 是独占、已满足依赖且与当前图兼容的 FIFO 快照。
READY 不足时仍输出退款回执，但该 lane 的描述符置空。

CAP_BENCH 测的是同语义 PTO/CANN 实现的设备 replay 时间，不是
vLLM 排队时间。3500 us 是独立待测目标：在相同到达与取消轨迹下，
与官方 vLLM/CANN 比较幸存请求从 READY 到首次 decode replay 提交
的 p99，并计入生产接线所需的快照构造、传输和排序成本。
"""

import math

import torch
import torch_npu
import pypto

import cap_bench_lib


T = 192
WIDTH = 8
READY_ROWS = T + 1
GENERATION_BASE = 0x1234_5678_9ABC_FFF0


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def refund_p(
    lease: pypto.Tensor((T, WIDTH), pypto.DT_FP32),
    receipt: pypto.Tensor((T, WIDTH), pypto.DT_FP32),
    current: pypto.Tensor((T, WIDTH), pypto.DT_FP32),
    ready: pypto.Tensor((READY_ROWS, WIDTH), pypto.DT_FP32),
    prefix: pypto.Tensor((T, T), pypto.DT_FP16),
    out_refund: pypto.Tensor((T, 1), pypto.DT_FP32),
    out_rows: pypto.Tensor((T, WIDTH), pypto.DT_FP32),
):
    pypto.set_cube_tile_shapes([16, 16], [128, 128], [128, 128], False)
    pypto.set_vec_tile_shapes(32, WIDTH)

    error = pypto.abs(pypto.sub(lease, receipt))
    distance = pypto.reshape(pypto.amax(error, -1), (T, 1))
    margin = pypto.add(pypto.mul(distance, -1.0), 1.0)
    refund = pypto.mul(pypto.add(margin, pypto.abs(margin)), 0.5)

    refund_row = pypto.reshape(pypto.cast(refund, pypto.DT_FP16), (1, T))
    ranks = pypto.matmul(refund_row, prefix, pypto.DT_FP16)
    indices = pypto.reshape(pypto.cast(ranks, pypto.DT_INT32), (T,))
    replacement = pypto.index_select(ready, 0, indices)

    out_rows[:] = pypto.add(
        current, pypto.mul(pypto.sub(replacement, current), refund)
    )
    out_refund[:] = refund


def generation_words(generation):
    return [(generation >> shift) & 0xFFFF for shift in (0, 16, 32, 48)]


def fixture(cancelled, ready_count, *, stale=None, blocked=()):
    """生成原始快照和独立的整数预言机；不在计时路径执行。

    lease/receipt 前四列是 uint64 generation 的 16-bit limb，第五列
    是资格位：receipt 固定为 1，lease 为 1 才表示容量尚未消费。
    无回执时首列为 -1。其余列为零。标签必须是精确整数。
    描述符是小整数编码，宽 ID 或地址须拆 limb，不能整体转成 FP32。
    ready[0] 和 ready_count 之后的行均为空描述符。
    stale 将 lane 映射到仅被翻转一个 bit 的代际 limb。
    """
    cancelled = set(cancelled)
    blocked = set(blocked)
    stale = {} if stale is None else stale
    lease_rows = []
    receipt_rows = []
    current_rows = []
    ready_rows = [[0] * WIDTH for _ in range(READY_ROWS)]
    expected_refund = []
    expected_rows = []

    for rank in range(1, ready_count + 1):
        ready_rows[rank] = [
            T + rank,
            *generation_words(GENERATION_BASE + T + rank),
            rank,
            0,
            0,
        ]

    ready_rank = 0
    for lane in range(T):
        generation = GENERATION_BASE + lane
        words = generation_words(generation)
        lease_rows.append([*words, int(lane not in blocked), 0, 0, 0])

        current_row = [lane + 1, *words, lane, 0, 0]
        current_rows.append(current_row)

        if lane in stale:
            stale_generation = generation ^ (1 << (16 * stale[lane]))
            receipt_rows.append([*generation_words(stale_generation), 1, 0, 0, 0])
        elif lane in cancelled:
            receipt_rows.append([*words, 1, 0, 0, 0])
        else:
            receipt_rows.append([-1, 0, 0, 0, 1, 0, 0, 0])

        refunded = lane in cancelled and lane not in stale and lane not in blocked
        expected_refund.append([int(refunded)])
        if refunded:
            ready_rank += 1
            expected_rows.append(ready_rows[ready_rank])
        else:
            expected_rows.append(current_row)

    return tuple(
        torch.tensor(rows, dtype=torch.float32)
        for rows in (
            lease_rows, receipt_rows, current_rows, ready_rows,
            expected_refund, expected_rows,
        )
    )


def build():
    torch.npu.set_device(0)

    nominal = fixture(range(0, 190, 10), ready_count=32)
    lease, receipt, current, ready = (value.npu() for value in nominal[:4])
    prefix = torch.ones((T, T), dtype=torch.float16).triu().contiguous().npu()

    refund_pto = torch.empty((T, 1), dtype=torch.float32, device=lease.device)
    refund_ref = torch.empty_like(refund_pto)
    rows_pto = torch.empty_like(current)
    rows_ref = torch.empty_like(current)
    mask_ref = torch.empty((T, 1), dtype=torch.bool, device=lease.device)

    def pto_fn():
        refund_p(lease, receipt, current, ready, prefix, refund_pto, rows_pto)

    def cann_fn():
        torch.all(torch.eq(lease, receipt), dim=-1, keepdim=True, out=mask_ref)
        refund_ref.copy_(mask_ref)
        ranks = torch.cumsum(refund_ref.reshape(T), dim=0)
        replacement = torch.index_select(ready, 0, ranks.to(torch.int32))
        torch.where(mask_ref, replacement, current, out=rows_ref)

    def load_case(case):
        for destination, source in zip((lease, receipt, current, ready), case[:4]):
            destination.copy_(source)

    def check_fn():
        cases = (
            fixture((), ready_count=T),
            fixture((0, 16, 191), ready_count=0),
            fixture((0, 16, 191), ready_count=1),
            fixture(
                (0, 15, 16, 17, 18, 19, 191),
                ready_count=3,
                stale={15: 0, 16: 1, 17: 2, 18: 3},
                blocked=(19,),
            ),
            fixture(range(T), ready_count=T),
            nominal,
        )
        maxdiff = 0.0
        for case in cases:
            load_case(case)
            pto_fn()
            cann_fn()
            expected_refund, expected_rows = (
                value.to(lease.device) for value in case[4:]
            )
            error = torch.stack((
                (refund_pto - refund_ref).abs().max(),
                (rows_pto - rows_ref).abs().max(),
                (refund_pto - expected_refund).abs().max(),
                (rows_pto - expected_rows).abs().max(),
                (refund_ref - expected_refund).abs().max(),
                (rows_ref - expected_rows).abs().max(),
            )).max().item()
            maxdiff = max(maxdiff, error if math.isfinite(error) else math.inf)

        return maxdiff

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=1e-6)
