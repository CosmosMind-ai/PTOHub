import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""kernel_cap.py — hbg_engram_dense_chain, FULL_DECODE_ONLY, 4 × [24, 5120].

两条路径使用相同的外部 CANN index_select，查表和历史写回都计入整段
NPUGraph replay。PTO 每个插入点只融合查表后的 gate、shortconv 和残差；
只将消费者需要的 BF16 残差和下一步历史写到持久张量。

题面未给出生产 gate 公式、shortconv 系数或插入点之间的层计算。本文件是
可独立对拍的捕获筛选件：采用逐元素 softsign gate、三 tap 因果卷积，并以
前一点的残差输出作为后一点的输入。CANN 路径执行同一公式，不冒充官方
V4.1 算子链，也不替换模型的 W4A8 GEMM。接入生产前须按实际算式和精度
边界替换两边，并保留实际层间依赖。

200 us 是四点查表后稠密段的独立初筛线，不用于本文件的含查表整段时间；
不能用整段时间减去孤立查表时间来判定该初筛线。
"""

import math

import torch
import torch_npu
import pypto

import cap_bench_lib


ROWS, HIDDEN = 24, 5120
SITES, TABLE_ROWS = 4, 4096
SHAPE = (ROWS, HIDDEN)
TAP_NOW, TAP_PREV, TAP_OLDER = 0.25, 0.125, -0.0625
TOL = 0.015625


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def engram_dense(
    hidden: pypto.Tensor((ROWS, HIDDEN), pypto.DT_BF16),
    lookup: pypto.Tensor((ROWS, HIDDEN), pypto.DT_BF16),
    prev: pypto.Tensor((ROWS, HIDDEN), pypto.DT_BF16),
    older: pypto.Tensor((ROWS, HIDDEN), pypto.DT_BF16),
    residual_out: pypto.Tensor((ROWS, HIDDEN), pypto.DT_BF16),
    history_out: pypto.Tensor((ROWS, HIDDEN), pypto.DT_BF16),
):
    pypto.set_vec_tile_shapes(4, 1280)
    hidden_f = pypto.cast(hidden, pypto.DT_FP32)
    lookup_f = pypto.cast(lookup, pypto.DT_FP32)
    prev_f = pypto.cast(prev, pypto.DT_FP32)
    older_f = pypto.cast(older, pypto.DT_FP32)

    score = pypto.mul(hidden_f, lookup_f)
    denom = pypto.add(pypto.abs(score), 1.0)
    gate = pypto.mul(pypto.add(pypto.div(score, denom), 1.0), 0.5)
    gated = pypto.mul(lookup_f, gate)

    conv = pypto.add(pypto.mul(gated, TAP_NOW), pypto.mul(prev_f, TAP_PREV))
    conv = pypto.add(conv, pypto.mul(older_f, TAP_OLDER))
    residual = pypto.add(hidden_f, pypto.add(gated, conv))

    residual_out[:] = pypto.cast(residual, pypto.DT_BF16)
    history_out[:] = pypto.cast(gated, pypto.DT_BF16)


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)
    device = torch.device("npu:0")

    def empty_bf16():
        return torch.empty(SHAPE, dtype=torch.bfloat16, device=device)

    def empty_fp32():
        return torch.empty(SHAPE, dtype=torch.float32, device=device)

    hidden_in = torch.randn(SHAPE, dtype=torch.bfloat16, device=device)
    tables = tuple(
        torch.randn((TABLE_ROWS, HIDDEN), dtype=torch.bfloat16, device=device)
        for _ in range(SITES)
    )
    ids_initial = tuple(
        torch.randint(TABLE_ROWS, (ROWS,), dtype=torch.int32, device=device)
        for _ in range(SITES)
    )
    ids_second = tuple((index + 1) % TABLE_ROWS for index in ids_initial)
    ids = tuple(index.clone() for index in ids_initial)
    prev_initial = tuple(torch.randn_like(hidden_in) for _ in range(SITES))
    older_initial = tuple(torch.randn_like(hidden_in) for _ in range(SITES))

    def make_ports():
        return tuple(
            (
                empty_bf16(),
                prev_initial[site].clone(),
                older_initial[site].clone(),
                empty_bf16(),
                empty_bf16(),
            )
            for site in range(SITES)
        )

    pto_ports = make_ports()
    cann_ports = make_ports()
    hidden_f, lookup_f, prev_f, older_f, score, denom, gated, conv = (
        empty_fp32() for _ in range(8)
    )

    def pto_fn():
        hidden = hidden_in
        for table, index, ports in zip(tables, ids, pto_ports):
            lookup, prev, older, residual_out, history_out = ports
            torch.index_select(table, 0, index, out=lookup)
            engram_dense(hidden, lookup, prev, older, residual_out, history_out)
            older.copy_(prev)
            prev.copy_(history_out)
            hidden = residual_out

    def cann_fn():
        hidden = hidden_in
        for table, index, ports in zip(tables, ids, cann_ports):
            lookup, prev, older, residual_out, history_out = ports
            torch.index_select(table, 0, index, out=lookup)

            hidden_f.copy_(hidden)
            lookup_f.copy_(lookup)
            prev_f.copy_(prev)
            older_f.copy_(older)

            torch.mul(hidden_f, lookup_f, out=score)
            torch.abs(score, out=denom)
            torch.add(denom, 1.0, out=denom)
            torch.div(score, denom, out=score)
            torch.add(score, 1.0, out=score)
            torch.mul(score, 0.5, out=score)
            torch.mul(lookup_f, score, out=gated)

            torch.mul(gated, TAP_NOW, out=conv)
            torch.add(conv, prev_f, alpha=TAP_PREV, out=conv)
            torch.add(conv, older_f, alpha=TAP_OLDER, out=conv)
            torch.add(gated, conv, out=conv)
            torch.add(hidden_f, conv, out=conv)

            residual_out.copy_(conv)
            history_out.copy_(gated)
            older.copy_(prev)
            prev.copy_(history_out)
            hidden = residual_out

    def reset_check_inputs():
        for index, initial in zip(ids, ids_initial):
            index.copy_(initial)
        for bank in (pto_ports, cann_ports):
            for ports, prev_seed, older_seed in zip(
                bank, prev_initial, older_initial
            ):
                ports[1].copy_(prev_seed)
                ports[2].copy_(older_seed)

    def check_fn():
        reset_check_inputs()
        differences = []
        for active_ids in (ids_initial, ids_second):
            for index, source in zip(ids, active_ids):
                index.copy_(source)
            pto_fn()
            cann_fn()
            for pto_site, cann_site in zip(pto_ports, cann_ports):
                for port in (0, 1, 2, 3):
                    differences.append(
                        (pto_site[port].float() - cann_site[port].float())
                        .abs()
                        .amax()
                    )

        reset_check_inputs()
        maxdiff = torch.stack(differences).amax().item()
        return maxdiff if math.isfinite(maxdiff) else float("inf")

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=TOL)
