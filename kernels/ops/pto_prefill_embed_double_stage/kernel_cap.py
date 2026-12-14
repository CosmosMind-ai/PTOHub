import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""连续 prefill embedding：双缓冲 H2D 对比单流串行。

分别运行 PTO_PREFILL_T=256、512、1024 python kernel_cap.py。
每次 replay 处理四块，计时包含 H2D、流间依赖和 embedding，
不包含额外的输出发布拷贝。输出在捕获时分配，replay 写回原址。
"""

import math
import os

import torch
import torch.nn.functional as F
import torch_npu

import cap_bench_lib


T = int(os.environ.get("PTO_PREFILL_T", "256"))
if T not in (256, 512, 1024):
    raise ValueError("PTO_PREFILL_T must be 256, 512, or 1024")

HIDDEN = 5120
VOCAB = 129280
CHUNKS = 4
SLOTS = 2


def build():
    torch.npu.set_device(0)
    device = torch.device("npu:0")
    generator = torch.Generator(device="cpu").manual_seed(0)

    host_ids = tuple(
        torch.empty((T,), dtype=torch.int32, pin_memory=True)
        for _ in range(CHUNKS)
    )
    for ids in host_ids:
        ids.random_(0, VOCAB, generator=generator)

    weight = torch.empty((VOCAB, HIDDEN), dtype=torch.bfloat16, device=device)
    weight.uniform_(-1.0, 1.0)

    slots = tuple(
        torch.empty((T,), dtype=torch.int32, device=device)
        for _ in range(SLOTS)
    )
    serial_slot = torch.empty_like(slots[0])

    dma_stream = torch.npu.Stream(device=device)
    fork = torch.npu.Event(enable_timing=False)
    ready = tuple(torch.npu.Event(enable_timing=False) for _ in range(CHUNKS))
    released = tuple(
        torch.npu.Event(enable_timing=False) for _ in range(CHUNKS - SLOTS)
    )

    pto_outputs = []
    cann_outputs = []

    def pto_fn():
        compute_stream = torch.npu.current_stream()
        fork.record(compute_stream)
        dma_stream.wait_event(fork)

        outputs = []
        for chunk in range(CHUNKS):
            slot = slots[chunk % SLOTS]
            with torch.npu.stream(dma_stream):
                if chunk >= SLOTS:
                    dma_stream.wait_event(released[chunk - SLOTS])
                slot.copy_(host_ids[chunk], non_blocking=True)
                ready[chunk].record(dma_stream)

            compute_stream.wait_event(ready[chunk])
            outputs.append(F.embedding(slot, weight))
            if chunk < CHUNKS - SLOTS:
                released[chunk].record(compute_stream)

        pto_outputs[:] = outputs

    def cann_fn():
        outputs = []
        for ids in host_ids:
            serial_slot.copy_(ids, non_blocking=True)
            outputs.append(F.embedding(serial_slot, weight))
        cann_outputs[:] = outputs

    def check_fn():
        """用原址更新的 pinned 输入验证两张图的连续 replay。"""
        verify_stream = torch.npu.Stream(device=device)
        torch.npu.synchronize()

        with torch.npu.stream(verify_stream):
            pto_fn()
            cann_fn()
        torch.npu.synchronize()

        pto_graph = torch.npu.NPUGraph()
        cann_graph = torch.npu.NPUGraph()
        with torch.npu.graph(pto_graph, stream=verify_stream):
            pto_fn()
        with torch.npu.graph(cann_graph, stream=verify_stream):
            cann_fn()
        torch.npu.synchronize()

        errors = []
        for _ in range(2):
            for ids in host_ids:
                ids.add_(1).remainder_(VOCAB)

            with torch.npu.stream(verify_stream):
                for output in (*pto_outputs, *cann_outputs):
                    output.fill_(float("nan"))
                pto_graph.replay()
                cann_graph.replay()

                for ids, pto_out, cann_out in zip(
                    host_ids, pto_outputs, cann_outputs
                ):
                    reference_ids = ids.to(device=device, dtype=torch.int64)
                    reference = weight.index_select(0, reference_ids).float()
                    errors.append((pto_out.float() - reference).abs().amax())
                    errors.append((cann_out.float() - reference).abs().amax())

            torch.npu.synchronize()

        maxdiff = torch.stack(errors).amax().item()
        pto_outputs.clear()
        cann_outputs.clear()
        return maxdiff if math.isfinite(maxdiff) else float("inf")

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=1e-8)
