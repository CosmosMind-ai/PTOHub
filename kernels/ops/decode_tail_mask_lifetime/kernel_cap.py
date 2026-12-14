import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""decode_tail_mask_lifetime：FULL_DECODE_ONLY 边界原型，支持 192/96。

契约：本步设备张量 live[0] 在 replay 期间不变；[0, live[0]) 是有效前缀。
只有证明不跨行读、无尾行副作用的节点，才能传播“不保证尾值”的张量。
需要 BF16 +0 尾行的消费边界，从调用方持久 slab 的保留零行收集；
这是行选择，不是乘零，能覆盖 NaN/Inf 尾行。保留行不得被任何生产者写入。

生产接入：保留官方算子的页表/slot 哨兵、长度、路由记录、量化 scale、
集合通信参与和采样状态语义。零激活不替代这些契约。未证明只读有效前缀
或需要其他中性值的边界，继续走官方路径。若保留行需要额外布局拷贝，
该拷贝必须纳入 replay；不能把它放到准备阶段。

本文件的 40 层是逐行 CANN add 测试链，“每层清尾”是对照实验配置，
不是已核实的 V4.1 生产清尾清单。CAP_BENCH 仅给出该测试链的 replay
结果。生产准入须核对真实 40 层图中可删除的清尾，并在 T=192 实测
其整步累计 80 us 门槛；候选整步必须计入全部新增掩码和边界物化。
"""

import argparse

import torch
import torch_npu
import pypto

import cap_bench_lib


HIDDEN = 5120
LAYERS = 40
BUCKET_96 = 96
BUCKET_192 = 192
TOL = 1e-6


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def neutralize_96(
    source: pypto.Tensor((97, HIDDEN), pypto.DT_BF16),
    row_table: pypto.Tensor((97, 96), pypto.DT_INT32),
    live: pypto.Tensor((1,), pypto.DT_INT32),
    output: pypto.Tensor((96, HIDDEN), pypto.DT_BF16),
):
    pypto.set_vec_tile_shapes(1, 96)
    row_ids = pypto.reshape(pypto.index_select(row_table, 0, live), [96])
    pypto.set_vec_tile_shapes(4, 512)
    output[:] = pypto.index_select(source, 0, row_ids)


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def neutralize_192(
    source: pypto.Tensor((193, HIDDEN), pypto.DT_BF16),
    row_table: pypto.Tensor((193, 192), pypto.DT_INT32),
    live: pypto.Tensor((1,), pypto.DT_INT32),
    output: pypto.Tensor((192, HIDDEN), pypto.DT_BF16),
):
    pypto.set_vec_tile_shapes(1, 192)
    row_ids = pypto.reshape(pypto.index_select(row_table, 0, live), [192])
    pypto.set_vec_tile_shapes(4, 512)
    output[:] = pypto.index_select(source, 0, row_ids)


def build(bucket=BUCKET_192):
    """返回作用于持久张量的两个 replay 入口和一个非捕获正确性检查。"""
    if bucket not in (BUCKET_96, BUCKET_192):
        raise ValueError(f"unsupported capture bucket: {bucket}")

    torch.npu.set_device(0)
    torch.manual_seed(0)
    neutralize = neutralize_96 if bucket == BUCKET_96 else neutralize_192
    shape = (bucket, HIDDEN)

    seed_input = torch.randn(shape, dtype=torch.bfloat16).npu()
    step_input = torch.empty_like(seed_input)
    biases = tuple(
        (torch.randn((LAYERS, HIDDEN), dtype=torch.float32) * 0.125)
        .to(torch.bfloat16)
        .npu()
        .unbind(0)
    )
    live = torch.empty((1,), dtype=torch.int32, device="npu")

    rows = torch.arange(bucket, dtype=torch.int32)
    lengths = torch.arange(bucket + 1, dtype=torch.int32)
    row_table = torch.where(rows[None, :] < lengths[:, None], rows[None, :], bucket)
    row_table = row_table.contiguous().npu()
    row_column = rows.reshape(bucket, 1).npu()
    ref_tail = torch.empty((bucket, 1), dtype=torch.bool, device="npu")

    pto_slabs = tuple(
        torch.empty((bucket + 1, HIDDEN), dtype=torch.bfloat16, device="npu")
        for _ in range(2)
    )
    for slab in pto_slabs:
        slab[bucket:].zero_()
    pto_views = tuple(slab[:bucket] for slab in pto_slabs)
    pto_output = torch.empty_like(step_input)
    ref_output = torch.empty_like(step_input)
    ref_scratch = tuple(torch.empty_like(step_input) for _ in range(2))

    def pto_fn():
        current = step_input
        for layer, bias in enumerate(biases):
            destination = pto_views[layer % 2]
            torch.add(current, bias, out=destination)
            current = destination
        neutralize(pto_slabs[(LAYERS - 1) % 2], row_table, live, pto_output)

    def cann_fn():
        torch.ge(row_column, live, out=ref_tail)
        current = step_input
        for layer, bias in enumerate(biases):
            destination = ref_output if layer == LAYERS - 1 else ref_scratch[layer % 2]
            torch.add(current, bias, out=destination)
            destination.masked_fill_(ref_tail, 0.0)
            current = destination

    def check_fn():
        worst = 0.0
        cases = (
            (bucket, 0.0),
            (1, float("nan")),
            (bucket - 1, float("inf")),
            (0, float("-inf")),
            (bucket // 2, 3.0),
        )
        for count, poison in cases:
            step_input.copy_(seed_input)
            step_input[count:].fill_(poison)
            live.fill_(count)
            pto_fn()
            cann_fn()

            candidate = pto_output.float()
            reference = ref_output.float()
            error = (candidate - reference).abs().amax()
            if count < bucket:
                error = torch.maximum(error, candidate[count:].abs().amax())
                error = torch.maximum(error, reference[count:].abs().amax())
            error = torch.where(torch.isfinite(error), error, float("inf"))
            worst = max(worst, error.item())

        step_input.copy_(seed_input)
        live.fill_(bucket - bucket // 4)
        torch.npu.synchronize()
        return worst

    step_input.copy_(seed_input)
    live.fill_(bucket - bucket // 4)
    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bucket", type=int, choices=(96, 192), default=192)
    args = parser.parse_args()

    pto_fn, cann_fn, check_fn = build(args.bucket)
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=TOL)
