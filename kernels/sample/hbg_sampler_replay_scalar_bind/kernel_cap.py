import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""FULL_DECODE_ONLY：从持久 ingress slab 绑定逐行采样标量。

CAP_T=6/24/96/192 选择静态档位，默认 192。每次进程只编译一个档位。

本候选的 ABI 假设为 FP32 [T,3] = [temperature, top_p, top_k]。
切点是正温度随机采样路径的首个 logits 消费者：FP32 logits / temperature。
后两列仍留在原 slab，由后续消费者读取；不计入本段，也不假装已完成
top-k/top-p 参数准备。greedy、温度归一化和 raw-logits 分支不在本候选内。

题面未提供官方镜像中该段的入口、字段 ABI 或实际 cast 链。
cann_fn 是同切点的 CANN 算子对照，不是已核验的官方链路。它不强制
物化 expand，不添加占位 cast；上线判定须换成镜像中核验过的同边界入口。

192 档的 12 us 是待测筛选线，不是预测。若此切点读写完整 FP32
[T,129280]，仅 logits 输入和输出就有约 199 MB 逻辑流量。
"""
import os

import torch
import torch_npu
import pypto

import cap_bench_lib


T = int(os.environ.get("CAP_T", "192"))
VOCAB = 129280

if T not in (6, 24, 96, 192):
    raise ValueError("CAP_T must be one of 6, 24, 96, 192")


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def sampler_scalar_bind(
    logits: pypto.Tensor((T, VOCAB), pypto.DT_FP32),
    ingress: pypto.Tensor((T, 3), pypto.DT_FP32),
    temperature_ids: pypto.Tensor((T,), pypto.DT_INT32),
    output: pypto.Tensor((T, VOCAB), pypto.DT_FP32),
):
    pypto.set_vec_tile_shapes(4, 1280)
    flat_ingress = pypto.reshape(ingress, (T * 3, 1))
    temperature = pypto.index_select(flat_ingress, 0, temperature_ids)
    output[:] = pypto.div(logits, temperature)


def build():
    """分配各自的持久输出；两个计时闭包均读取同一份原始 ingress。"""
    torch.npu.set_device(0)
    torch.manual_seed(0)
    device = torch.device("npu:0")

    logits = torch.empty((T, VOCAB), dtype=torch.float32, device=device)
    logits.uniform_(-4.0, 4.0)
    ingress = torch.empty((T, 3), dtype=torch.float32, device=device)
    pto_output = torch.empty_like(logits)
    cann_output = torch.empty_like(logits)

    rows = torch.arange(T, dtype=torch.int32, device=device)
    temperature_ids = rows * 3
    row_fraction = (rows.to(torch.float32) + 0.5) / T
    initial = torch.stack(
        (0.5 + row_fraction, 0.80 + 0.15 * row_fraction, 1.0 + rows),
        dim=1,
    )
    updated = torch.stack(
        (1.5 + row_fraction.flip(0), 0.70 + 0.20 * row_fraction, 2.0 + rows),
        dim=1,
    )
    ingress.copy_(initial)

    def pto_fn():
        sampler_scalar_bind(logits, ingress, temperature_ids, pto_output)

    def cann_fn():
        temperature = ingress.select(1, 0).contiguous().unsqueeze(1)
        torch.div(logits, temperature.expand_as(logits), out=cann_output)

    def output_maxdiff():
        difference = (pto_output - cann_output).abs().amax().item()
        return difference if difference == difference else float("inf")

    def check_fn():
        """复用同一正确性图验证 slab 原址更新；不测时。"""
        ingress.copy_(initial)
        pto_fn()
        cann_fn()
        maxdiff = output_maxdiff()
        graph = torch.npu.NPUGraph()
        try:
            try:
                with torch.npu.graph(graph):
                    pto_fn()
            except RuntimeError:
                return maxdiff

            for payload in (initial, updated):
                ingress.copy_(payload)
                pto_output.fill_(float("nan"))
                graph.replay()
                cann_fn()
                maxdiff = max(maxdiff, output_maxdiff())
            return maxdiff
        finally:
            ingress.copy_(initial)

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=2e-5)
