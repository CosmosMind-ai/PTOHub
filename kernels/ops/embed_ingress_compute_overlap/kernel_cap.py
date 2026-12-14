import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""kernel_cap.py — embedding ingress 双缓冲的设备侧初筛。

默认测 4 个 bf16[2048,5120] chunk；用 EMBED_CHUNK=256/1024/2048
切换档位。每个进程只编译一个静态形状，chunk 档位不是 decode batch 档位。

A: 串行 H2D + 官方 CANN RMSNorm。
B: 双槽 H2D ring + PTO RMSNorm。下一 chunk 的 DMA 只等待目标槽
   的上一任读者，不等待当前 chunk 的计算完成。

RMSNorm 是入口消费者代理，不是完整 W4A8 prefill。本测量从相同的
pinned 输入就绪开始，到最后一个 chunk 的持久输出写完结束，包含首槽
H2D、槽复用和尾部排空。它不测生产 TTFT，也不把 PTO 与 CANN 的
RMSNorm 时间差归因于 DMA overlap。生产归因需用同一真实 prefill
消费者做串行/双缓冲消融，再对官方 CANN 路径测入口至首 token p95。

单核可捕获不代表 pinned H2D 和跨流事件可捕获。由 verdict 的捕获
流程验证整条路径；不在脚本内降级为 eager 或把 DMA 挪出计时区。
"""

import os

import torch
import torch_npu
import pypto

import cap_bench_lib


CHUNK = int(os.environ.get("EMBED_CHUNK", "2048"))
if CHUNK not in (256, 1024, 2048):
    raise ValueError("EMBED_CHUNK must be 256, 1024, or 2048")

HIDDEN = 5120
NUM_CHUNKS = 4
EPS = 1e-6
TOL = 0.03125


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def consume_embed(
    embed: pypto.Tensor((CHUNK, HIDDEN), pypto.DT_BF16),
    weight: pypto.Tensor((HIDDEN,), pypto.DT_BF16),
    output: pypto.Tensor((CHUNK, HIDDEN), pypto.DT_BF16),
):
    pypto.set_vec_tile_shapes(4, 1280)
    output[:] = pypto.rms_norm(embed, weight, epsilon=EPS)


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)
    shape = (CHUNK, HIDDEN)

    host_chunks = tuple(
        torch.randn(shape, dtype=torch.bfloat16).pin_memory()
        for _ in range(NUM_CHUNKS)
    )
    weight = torch.empty(HIDDEN, dtype=torch.bfloat16).uniform_(0.75, 1.25).npu()

    def device_chunk():
        return torch.empty(shape, dtype=torch.bfloat16, device="npu")

    slots = (device_chunk(), device_chunk())
    serial_slot = device_chunk()
    pto_scratch = device_chunk()
    pto_outputs = tuple(device_chunk() for _ in range(NUM_CHUNKS))
    cann_outputs = tuple(device_chunk() for _ in range(NUM_CHUNKS))

    dma_stream = torch.npu.Stream()
    fork = torch.npu.Event(enable_timing=False)
    ready = tuple(torch.npu.Event(enable_timing=False) for _ in host_chunks)
    released = tuple(
        torch.npu.Event(enable_timing=False) for _ in range(NUM_CHUNKS - 2)
    )

    def pto_fn():
        compute_stream = torch.npu.current_stream()
        fork.record(compute_stream)

        with torch.npu.stream(dma_stream):
            dma_stream.wait_event(fork)

        for index, source in enumerate(host_chunks):
            slot = slots[index % 2]
            with torch.npu.stream(dma_stream):
                if index >= 2:
                    dma_stream.wait_event(released[index - 2])
                slot.copy_(source, non_blocking=True)
                ready[index].record(dma_stream)

            compute_stream.wait_event(ready[index])
            consume_embed(slot, weight, pto_scratch)
            if index < len(released):
                released[index].record(compute_stream)

            pto_outputs[index].copy_(pto_scratch, non_blocking=True)

    def cann_fn():
        for source, output in zip(host_chunks, cann_outputs):
            serial_slot.copy_(source, non_blocking=True)
            normalized, _ = torch_npu.npu_rms_norm(
                serial_slot, weight, epsilon=EPS
            )
            output.copy_(normalized, non_blocking=True)

    def check_fn():
        pto_fn()
        cann_fn()
        maxdiff = torch.stack(
            tuple(
                (actual.float() - expected.float()).abs().amax()
                for actual, expected in zip(pto_outputs, cann_outputs)
            )
        ).amax()
        torch.npu.synchronize()
        return maxdiff.item()

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=TOL)
