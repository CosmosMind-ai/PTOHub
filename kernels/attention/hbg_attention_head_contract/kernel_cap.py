import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""40 层 attention 输入布局融合代理；不依赖 serving 工厂。"""

import math

import torch
import torch_npu
import pypto

import cap_bench_lib


LAYERS = 40
TOKENS = 24
HEADS = 64
WIDTH = 512
ROWS = TOKENS * HEADS
KV_LEN = 32
VALUE_WIDTH = 64
EPS = 1e-6
TOL = 0.02

THD_SHAPE = (TOKENS, HEADS, WIDTH)
THD_STRIDE = (HEADS * WIDTH, WIDTH, 1)


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def produce_q(
    source: pypto.Tensor((ROWS, WIDTH), pypto.DT_BF16),
    weight: pypto.Tensor((WIDTH,), pypto.DT_BF16),
    destination: pypto.Tensor((ROWS, WIDTH), pypto.DT_BF16),
):
    pypto.set_vec_tile_shapes(4, 512)
    destination[:] = pypto.rms_norm(source, weight, epsilon=EPS)


def consume_q(query_thd, key_columns, values):
    """共享 KV 的 dense attention 代理；THD 到二维行视图不物化。"""
    query_rows = query_thd.view(ROWS, WIDTH)
    scores = torch.mm(query_rows, key_columns)
    probabilities = torch.softmax(scores, dim=-1)
    return torch.mm(probabilities, values)


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)

    def make_input(shape, lower, upper):
        return torch.empty(shape, dtype=torch.float32).uniform_(
            lower, upper
        ).to(torch.bfloat16).npu()

    layers = []
    key_bound = WIDTH ** -0.5
    for _ in range(LAYERS):
        source_thd = make_input(THD_SHAPE, -1.0, 1.0)
        weight = make_input((WIDTH,), 0.75, 1.25)
        key_columns = make_input((WIDTH, KV_LEN), -key_bound, key_bound)
        values = make_input((KV_LEN, VALUE_WIDTH), -1.0, 1.0)
        destination_thd = torch.empty(THD_SHAPE, dtype=torch.bfloat16).npu()

        if source_thd.stride() != THD_STRIDE:
            raise RuntimeError("源张量不是连续 THD")
        if destination_thd.stride() != THD_STRIDE:
            raise RuntimeError("PTO 输出不满足代理消费端的连续 THD 布局")

        layers.append((
            source_thd,
            source_thd.view(ROWS, WIDTH),
            weight,
            destination_thd,
            destination_thd.view(ROWS, WIDTH),
            key_columns,
            values,
        ))

    layers = tuple(layers)

    def pto_fn():
        outputs = []
        for (
            _source_thd, source_rows, weight, destination_thd,
            destination_rows, key_columns, values,
        ) in layers:
            produce_q(source_rows, weight, destination_rows)
            outputs.append(consume_q(destination_thd, key_columns, values))
        return outputs

    def cann_step(collect_queries=False):
        outputs = []
        queries = []
        for (
            source_thd, _source_rows, weight, _destination_thd,
            _destination_rows, key_columns, values,
        ) in layers:
            source_htd = source_thd.transpose(0, 1).contiguous()
            normalized_rows = torch_npu.npu_rms_norm(
                source_htd.view(ROWS, WIDTH), weight, epsilon=EPS
            )[0]
            query_thd = normalized_rows.view(
                HEADS, TOKENS, WIDTH
            ).transpose(0, 1).contiguous()
            outputs.append(consume_q(query_thd, key_columns, values))
            if collect_queries:
                queries.append(query_thd)
        return outputs, queries

    def cann_fn():
        outputs, _ = cann_step()
        return outputs

    def check_fn():
        actual_outputs = pto_fn()
        expected_outputs, expected_queries = cann_step(collect_queries=True)
        errors = []
        for layer, actual, expected, expected_query in zip(
            layers, actual_outputs, expected_outputs, expected_queries
        ):
            actual_query = layer[3]
            errors.append(
                (actual_query.float() - expected_query.float()).abs().max()
            )
            errors.append((actual.float() - expected.float()).abs().max())

        maxdiff = torch.stack(errors).max().item()
        return maxdiff if math.isfinite(maxdiff) else float("inf")

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=TOL)
