import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""hbg_layer_static_field_alias: standalone synthetic replay benchmark."""

import os
import sys

import cap_bench_lib
import pypto
import torch
import torch_npu


CAPTURE_SIZES = (6, 24, 96, 192)
CAPTURE_SIZE = int(os.environ.get("HBG_CAPTURE_SIZE", "192"))
if CAPTURE_SIZE not in CAPTURE_SIZES:
    raise ValueError(f"HBG_CAPTURE_SIZE must be one of {CAPTURE_SIZES}")

LAYER_COUNT = 40
ROWS = 4
WIDTH = 128 if CAPTURE_SIZE <= 128 else 256
EPS = 1e-6


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def publish_field(
    source: pypto.Tensor((ROWS, WIDTH), pypto.DT_BF16),
    weight: pypto.Tensor((WIDTH,), pypto.DT_BF16),
    slab: pypto.Tensor((ROWS, WIDTH), pypto.DT_BF16),
):
    pypto.set_vec_tile_shapes(ROWS, WIDTH)
    slab[:] = pypto.rms_norm(source, weight, epsilon=EPS)


def _capture(body):
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        body()
    return graph


def _same_bf16_bits(actual, expected_cpu):
    actual_cpu = actual.cpu()
    return torch.equal(
        actual_cpu.view(torch.int16),
        expected_cpu.view(torch.int16),
    )


def build():
    torch.npu.set_device(0)
    dtype = torch.bfloat16

    pattern = (
        (torch.arange(ROWS * WIDTH) % 2) * 2 - 1
    ).reshape(ROWS, WIDTH).to(dtype)
    patterns_cpu = (pattern, -pattern)
    patterns_npu = tuple(value.npu() for value in patterns_cpu)
    step_source = patterns_npu[0].clone()
    weight = torch.ones(WIDTH, dtype=dtype).npu()

    hbg_layer_parameter_slab = torch.zeros(ROWS, WIDTH, dtype=dtype).npu()
    shared_field = hbg_layer_parameter_slab[0, :CAPTURE_SIZE]
    pto_fields = (shared_field,) * LAYER_COUNT
    cann_fields = tuple(
        torch.zeros(CAPTURE_SIZE, dtype=dtype).npu()
        for _ in range(LAYER_COUNT)
    )

    bias_values = tuple(2 * (index + 1) for index in range(LAYER_COUNT))
    layer_biases = tuple(
        torch.full((CAPTURE_SIZE,), value, dtype=dtype).npu()
        for value in bias_values
    )
    pto_outputs = tuple(torch.empty_like(shared_field) for _ in range(LAYER_COUNT))
    cann_outputs = tuple(torch.empty_like(shared_field) for _ in range(LAYER_COUNT))

    def consume(fields, outputs):
        for field, bias, output in zip(fields, layer_biases, outputs):
            torch.add(field, bias, out=output)

    def pto_fn():
        publish_field(step_source, weight, hbg_layer_parameter_slab)
        consume(pto_fields, pto_outputs)

    def cann_fn():
        produced = torch_npu.npu_rms_norm(step_source, weight, epsilon=EPS)[0]
        active_field = produced[0, :CAPTURE_SIZE]
        for field in cann_fields:
            field.copy_(active_field)
        consume(cann_fields, cann_outputs)

    def check_fn():
        """Return 0 for bitwise equality, +inf on any mismatch."""
        step_source.copy_(patterns_npu[0])
        cann_fn()
        pto_fn()
        torch.npu.synchronize()

        cann_graph = _capture(cann_fn)
        torch.npu.synchronize()
        pto_graph = _capture(pto_fn)
        torch.npu.synchronize()

        matched = True
        for case_id, staged_source in enumerate(patterns_npu):
            step_source.copy_(staged_source)
            torch.npu.synchronize()
            cann_graph.replay()
            pto_graph.replay()
            torch.npu.synchronize()

            expected_field = patterns_cpu[case_id][0, :CAPTURE_SIZE].contiguous()
            for fields, outputs in (
                (cann_fields, cann_outputs),
                (pto_fields, pto_outputs),
            ):
                for field, output, bias in zip(fields, outputs, bias_values):
                    expected_output = (expected_field.float() + bias).to(dtype)
                    if not _same_bf16_bits(field, expected_field):
                        matched = False
                    if not _same_bf16_bits(output, expected_output):
                        matched = False

        step_source.copy_(patterns_npu[0])
        torch.npu.synchronize()
        return 0.0 if matched else float("inf")

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    print(
        f"hbg_layer_static_field_alias: synthetic replay only; "
        f"T={CAPTURE_SIZE}, publisher={ROWS}x{WIDTH}",
        file=sys.stderr,
        flush=True,
    )
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=1e-6)
