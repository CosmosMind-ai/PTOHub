import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""kernel_cap.py — BF16 embedding 到首层 glue 的零拷贝交接初筛。

CAP_T=6/24/96/192，每个进程只捕获一个静态形状。
PTO 路要求 embedding 已是首层可直接读取的连续布局，且在消费完成前
不会被覆盖。两路均从已物化 embedding 的就绪边界开始，到 RMS glue
完成为止；查表不计时，流间等待留在图内。
"""

import math
import os

import cap_bench_lib
import pypto
import torch
import torch_npu


T = int(os.environ.get("CAP_T", "192"))
if T not in (6, 24, 96, 192):
    raise ValueError("CAP_T must be one of 6, 24, 96, 192")

H = 5120
EPS = 1e-6
TILE_ROWS = 2 if T == 6 else 4


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def first_glue(
    dense: pypto.Tensor((T, H), pypto.DT_BF16),
    weight: pypto.Tensor((H,), pypto.DT_BF16),
    output: pypto.Tensor((T, H), pypto.DT_BF16),
):
    pypto.set_vec_tile_shapes(TILE_ROWS, 1280)
    output[:] = pypto.rms_norm(dense, weight, epsilon=EPS)


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)

    embedding = torch.randn(T, H, dtype=torch.bfloat16).npu()
    weight = torch.linspace(0.5, 1.0, H, dtype=torch.float32)
    weight = weight.to(torch.bfloat16).npu()

    pto_dense = embedding
    cann_dense = torch.empty_like(embedding)
    pto_output = torch.empty_like(embedding)
    cann_output = torch.empty_like(embedding)

    def bind_path(dense, output, copy_required):
        """计时流发出就绪依赖，等生产者交接后在原流执行 glue。"""
        producer = torch.npu.Stream()
        embedding_ready = torch.npu.Event()
        dense_ready = torch.npu.Event()

        def run():
            consumer = torch.npu.current_stream()
            embedding_ready.record(consumer)
            with torch.npu.stream(producer):
                producer.wait_event(embedding_ready)
                if copy_required:
                    dense.copy_(embedding)
                dense_ready.record(producer)
            consumer.wait_event(dense_ready)
            first_glue(dense, weight, output)

        return run

    pto_fn = bind_path(pto_dense, pto_output, copy_required=False)
    cann_fn = bind_path(cann_dense, cann_output, copy_required=True)

    def check_fn():
        """捕获外检查基线搬运、两路输出及独立 CANN 数值参考。"""
        for tensor in (cann_dense, pto_output, cann_output):
            tensor.fill_(float("nan"))

        pto_fn()
        cann_fn()
        reference = torch_npu.npu_rms_norm(
            embedding, weight, epsilon=EPS
        )[0].float()

        torch.npu.synchronize()
        if not torch.equal(cann_dense, embedding):
            return math.inf

        pto_fp32 = pto_output.float()
        cann_fp32 = cann_output.float()
        maxdiff = torch.stack(
            (
                (pto_fp32 - cann_fp32).abs().amax(),
                (pto_fp32 - reference).abs().amax(),
                (cann_fp32 - reference).abs().amax(),
            )
        ).amax().item()
        return maxdiff if math.isfinite(maxdiff) else math.inf

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=0.02)
