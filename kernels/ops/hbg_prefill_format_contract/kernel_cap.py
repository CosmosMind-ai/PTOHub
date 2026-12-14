import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""hbg_prefill_format_contract：自包含的 ND 层间物化消除代理。"""

import math
from dataclasses import dataclass

import torch
import torch_npu
import pypto

import cap_bench_lib


ROWS, HIDDEN, LAYERS = 512, 5120, 40
SHAPE = (ROWS, HIDDEN)
EPS = 1e-6
TOL = 0.02


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def rms_probe(
    source: pypto.Tensor((ROWS, HIDDEN), pypto.DT_BF16),
    weight: pypto.Tensor((HIDDEN,), pypto.DT_BF16),
    output: pypto.Tensor((ROWS, HIDDEN), pypto.DT_BF16),
):
    pypto.set_vec_tile_shapes(4, 1280)
    output[:] = pypto.rms_norm(source, weight, epsilon=EPS)


@dataclass(frozen=True)
class DensePort:
    """仅描述本脚本自行分配的无 padding ND 缓冲区。"""

    layout: str
    dtype: torch.dtype
    shape: tuple
    byte_strides: tuple
    span_bytes: int
    alignment: int

    def layout_key(self):
        return (
            self.layout,
            self.dtype,
            self.shape,
            self.byte_strides,
            self.span_bytes,
        )


OUTPUT_PORT = DensePort(
    "ND", torch.bfloat16, SHAPE, (HIDDEN * 2, 2), ROWS * HIDDEN * 2, 32
)
INPUT_PORT = DensePort(
    "ND", torch.bfloat16, SHAPE, (HIDDEN * 2, 2), ROWS * HIDDEN * 2, 32
)


def new_nd_buffer():
    """只接受这里创建的整块缓冲区，不用 stride 推断私有格式。"""
    return torch.zeros(SHAPE, dtype=torch.bfloat16).npu()


def can_share(source, producer, consumer):
    """构建期核验；不满足契约时由调用方保留两次物化。"""
    if producer.layout != "ND" or producer.layout_key() != consumer.layout_key():
        return False

    element_bytes = source.element_size()
    address = source.data_ptr()
    return (
        source.dtype == producer.dtype
        and tuple(source.shape) == producer.shape
        and source.storage_offset() == 0
        and source.is_contiguous()
        and tuple(step * element_bytes for step in source.stride())
        == producer.byte_strides
        and source.numel() * element_bytes == producer.span_bytes
        and address != 0
        and address % producer.alignment == 0
        and address % consumer.alignment == 0
    )


def build_runner(model_input, weights, *, allow_view):
    """预编排 39 条层间边，并返回一次完整前向及其持久输出。

    两个输出槽轮流写入，消费者只读上一层的槽，写入另一个槽。
    两个物化槽仅在当前边使用。所有操作在同一流上按顺序提交，
    因而下次复用槽之前，本次对该槽的读取已排在复用写入之前。
    """
    slots = (new_nd_buffer(), new_nd_buffer())
    materialize = (new_nd_buffer(), new_nd_buffer())
    steps = []
    source = model_input

    for layer, weight in enumerate(weights):
        target = slots[layer % len(slots)]
        if layer == 0 or (
            allow_view and can_share(source, OUTPUT_PORT, INPUT_PORT)
        ):
            transfers = ()
        else:
            transfers = materialize
        steps.append((source, weight, target, transfers))
        source = target

    steps = tuple(steps)
    final_output = source

    def run():
        for source, weight, target, transfers in steps:
            for buffer in transfers:
                buffer.copy_(source)
                source = buffer
            result, _ = torch_npu.npu_rms_norm(source, weight, epsilon=EPS)
            target.copy_(result)

    return run, final_output


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)

    model_input = torch.randn(SHAPE, dtype=torch.bfloat16).npu()
    weights = (
        torch.full((HIDDEN,), 0.25, dtype=torch.bfloat16).npu(),
    ) + tuple(
        (1.0 + 0.02 * torch.randn(HIDDEN)).to(torch.bfloat16).npu()
        for _ in range(LAYERS - 1)
    )
    probe_output = new_nd_buffer()

    pto_run, pto_output = build_runner(model_input, weights, allow_view=True)
    cann_run, cann_output = build_runner(model_input, weights, allow_view=False)

    def pto_fn():
        pto_run()

    def cann_fn():
        cann_run()

    def check_fn():
        pto_fn()
        cann_fn()
        rms_probe(model_input, weights[0], probe_output)
        probe_ref, _ = torch_npu.npu_rms_norm(
            model_input, weights[0], epsilon=EPS
        )

        prefill_diff = (pto_output.float() - cann_output.float()).abs().max()
        probe_diff = (probe_output.float() - probe_ref.float()).abs().max()
        torch.npu.synchronize()
        prefill_error = prefill_diff.item()
        probe_error = probe_diff.item()
        if not math.isfinite(prefill_error) or not math.isfinite(probe_error):
            return float("inf")
        if prefill_error != 0.0:
            return float("inf")
        return probe_error

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=TOL)
