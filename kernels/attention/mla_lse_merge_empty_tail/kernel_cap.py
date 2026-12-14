import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""mla_lse_merge_empty_tail — V4.1-Flash W4A8, FULL_DECODE_ONLY, T24.

生产挂点待核实，默认不上线。本文件未在目标镜像或 NPU 上运行。
从 vllm_ascend/worker/model_runner_v1.py:NPUModelRunner.execute_model
跟踪实际捕获的 model forward。优先核对
vllm_ascend/attention/mla_v1.py 的 decode 分支，也要确认 V4.1 实际
是否分派到 vllm_ascend/attention/sfa_v1.py。这里的文件名是核查入口，
不是已证实的生产调用栈。

替换边界：连续 partition 的 (LSE, partial V, valid) 已经落到设备缓冲区，
而第一个 merged V 消费者还未执行。merge_into() 一次 JIT 调用替换：
  1. 空尾屏蔽 + partition LSE ReduceMax；
  2. Sub + Exp 重标定；
  3. Mul + partition ReduceSum（分子和分母）；
  4. 安全归一化 + 原输出 dtype 写回。
不替换 partition producer，不读页表，不改 QLI、投影或 collective。

若生产 attention op 内部已经完成合并，或只暴露最终 V，则没有此挂点，
直接判废。不拆原生 op，不新建 pack/mask 链来制造对照。还须核实本地
H=64、V 宽度=512、布局、有效前缀、LSE 底数、舍入点及空行语义；
若 merged LSE 也是 live-out，本版本不能替换。

CAP_BENCH 中的 CANN 路径是四段同形状算术对照，不是已核实的生产基线。
cann_fn 将四段串接在同一个 replay 中；生产签收时还需用原调用链的
设备 trace 核对四段实测和以及替换项。36.1 us 只是相邻 PTO 初筛预算。
"""

import os

import torch
import torch_npu
import pypto

import cap_bench_lib


TOKENS = 24
HEADS = 64
ROWS = TOKENS * HEADS
VALUE_WIDTH = 512
PARTITIONS = int(os.environ.get("MLA_PARTITIONS", "4"))
TOL = 0.02
NEG_INF = float("-inf")

if PARTITIONS not in (4, 8):
    raise ValueError("MLA_PARTITIONS must be 4 or 8")


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def mla_lse_merge(
    lse: pypto.Tensor((ROWS, PARTITIONS), pypto.DT_FP32),
    partial: pypto.Tensor((PARTITIONS, ROWS, VALUE_WIDTH), pypto.DT_BF16),
    valid: pypto.Tensor((ROWS, PARTITIONS), pypto.DT_BOOL),
    output: pypto.Tensor((ROWS, VALUE_WIDTH), pypto.DT_BF16),
):
    """Natural-log LSE; normalized partial V; empty output is +0."""
    pypto.set_vec_tile_shapes(8, 512)

    zero_row = pypto.full([ROWS, 1], 0.0, pypto.DT_FP32)
    one_row = pypto.full([ROWS, 1], 1.0, pypto.DT_FP32)
    zero_value = pypto.full([ROWS, VALUE_WIDTH], 0.0, pypto.DT_FP32)
    minus_inf = pypto.full([ROWS, PARTITIONS], NEG_INF, pypto.DT_FP32)

    row_live = pypto.view(valid, [ROWS, 1], [0, 0])
    masked_lse = pypto.where(valid, lse, minus_inf)
    row_max = pypto.reshape(pypto.amax(masked_lse, -1), [ROWS, 1])
    safe_max = pypto.where(row_live, row_max, zero_row)
    weights = pypto.exp(pypto.sub(masked_lse, safe_max))

    first = pypto.reshape(
        pypto.view(partial, [1, ROWS, VALUE_WIDTH], [0, 0, 0]),
        [ROWS, VALUE_WIDTH],
    )
    first = pypto.where(row_live, pypto.cast(first, pypto.DT_FP32), zero_value)
    mass = pypto.view(weights, [ROWS, 1], [0, 0])
    numerator = pypto.mul(first, mass)

    for slot in range(1, PARTITIONS):
        slot_live = pypto.view(valid, [ROWS, 1], [0, slot])
        slot_weight = pypto.view(weights, [ROWS, 1], [0, slot])
        slot_value = pypto.reshape(
            pypto.view(partial, [1, ROWS, VALUE_WIDTH], [slot, 0, 0]),
            [ROWS, VALUE_WIDTH],
        )
        slot_value = pypto.where(
            slot_live, pypto.cast(slot_value, pypto.DT_FP32), zero_value
        )
        numerator = pypto.add(numerator, pypto.mul(slot_value, slot_weight))
        mass = pypto.add(mass, slot_weight)

    safe_mass = pypto.where(row_live, mass, one_row)
    merged = pypto.mul(numerator, pypto.reciprocal(safe_mass))
    output[:] = pypto.cast(merged, pypto.DT_BF16)


def merge_into(lse, partial, valid, output):
    """Serving entry: buffers are caller-owned and have stable addresses.

    Select this entry before capture, based on the verified static ABI.
    `valid` must be an existing producer output with a valid prefix in every
    row. Slot 0 is therefore a row-live bit, even when all slots are empty.
    No feature probing, layout conversion, or fallback runs in capture.
    """
    mla_lse_merge(lse, partial, valid, output)


def build():
    required = ("exp", "where", "view", "DT_BOOL")
    missing = [name for name in required if not hasattr(pypto, name)]
    if missing:
        raise RuntimeError("Installed PyPTO lacks: " + ", ".join(missing))

    torch.npu.set_device(0)
    device = torch.device("npu:0")
    stats_shape = (ROWS, PARTITIONS)
    value_shape = (PARTITIONS, ROWS, VALUE_WIDTH)
    output_shape = (ROWS, VALUE_WIDTH)

    def empty(shape, dtype=torch.float32):
        return torch.empty(shape, dtype=dtype, device=device)

    lse = empty(stats_shape)
    partial = empty(value_shape, torch.bfloat16)
    valid = empty(stats_shape, torch.bool)
    pto_output = empty(output_shape, torch.bfloat16)
    cann_output = empty(output_shape, torch.bfloat16)

    row_live = valid[:, :1]
    value_live = valid.T.unsqueeze(-1)
    masked_lse = empty(stats_shape)
    row_max = empty((ROWS, 1))
    safe_max = empty((ROWS, 1))
    shifted = empty(stats_shape)
    weights = empty(stats_shape)
    broadcast_weights = weights.T.unsqueeze(-1)
    clean_partial = empty(value_shape, torch.bfloat16)
    weighted = empty(value_shape)
    numerator = empty(output_shape)
    mass = empty((ROWS, 1))
    safe_mass = empty((ROWS, 1))
    inverse_mass = empty((ROWS, 1))
    normalized = empty(output_shape)

    zero_fp32 = torch.zeros((), dtype=torch.float32, device=device)
    zero_bf16 = torch.zeros((), dtype=torch.bfloat16, device=device)
    one_fp32 = torch.ones((), dtype=torch.float32, device=device)
    minus_inf = torch.full((), NEG_INF, dtype=torch.float32, device=device)

    def stage_max():
        torch.where(valid, lse, minus_inf, out=masked_lse)
        torch.amax(masked_lse, dim=1, keepdim=True, out=row_max)
        torch.where(row_live, row_max, zero_fp32, out=safe_max)

    def stage_rescale():
        torch.sub(masked_lse, safe_max, out=shifted)
        torch.exp(shifted, out=weights)

    def stage_weighted_sum():
        torch.where(value_live, partial, zero_bf16, out=clean_partial)
        torch.mul(clean_partial, broadcast_weights, out=weighted)
        torch.sum(weighted, dim=0, out=numerator)
        torch.sum(weights, dim=1, keepdim=True, out=mass)

    def stage_normalize():
        torch.where(row_live, mass, one_fp32, out=safe_mass)
        torch.reciprocal(safe_mass, out=inverse_mass)
        torch.mul(numerator, inverse_mass, out=normalized)
        cann_output.copy_(normalized)

    def pto_fn():
        merge_into(lse, partial, valid, pto_output)

    def cann_fn():
        stage_max()
        stage_rescale()
        stage_weighted_sum()
        stage_normalize()

    def load_case(seed, all_empty=False):
        generator = torch.Generator().manual_seed(seed)
        lengths = (torch.arange(ROWS) + seed) % (PARTITIONS + 1)
        if all_empty:
            lengths.zero_()
        host_valid = torch.arange(PARTITIONS)[None, :] < lengths[:, None]
        host_lse = torch.randn(stats_shape, generator=generator) * 12.0
        host_lse[::17] = -256.0
        host_lse.masked_fill_(~host_valid, float("nan"))

        host_partial = torch.randn(value_shape, generator=generator).to(torch.bfloat16)
        host_partial.masked_fill_(~host_valid.T.unsqueeze(-1), float("nan"))
        lse.copy_(host_lse)
        partial.copy_(host_partial)
        valid.copy_(host_valid)

    def check_fn():
        worst = 0.0
        for seed, all_empty in ((0, False), (7, False), (11, True)):
            load_case(seed, all_empty)
            pto_output.fill_(float("nan"))
            cann_output.fill_(float("nan"))
            pto_fn()
            cann_fn()

            actual = pto_output.float()
            expected = cann_output.float()
            empty_rows = ~row_live
            bad_empty = empty_rows & (
                (actual != 0) | (expected != 0)
                | torch.signbit(actual) | torch.signbit(expected)
            )
            if bad_empty.any().item():
                return float("inf")
            if not (torch.isfinite(actual) & torch.isfinite(expected)).all().item():
                return float("inf")

            row_error = (actual - expected).abs().amax(dim=1)
            row_scale = expected.abs().amax(dim=1).clamp_min(1e-6)
            worst = max(worst, (row_error / row_scale).amax().item())

        load_case(0)
        return worst

    load_case(0)
    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=TOL)
