import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""kernel_cap.py — FULL_DECODE_ONLY 的 [192, 131072] FP32 行 Softmax 筛选。

仅当生产采样回退确实消费完整概率矩阵，且同口径 CANN replay
实测 >150 µs 时立项；160 µs 是筛选参考，不是实测值。
验收要求：数值过门、capturable=1、pto_us < cann_us。上线前用设备
trace 确认 PTO 编译后只发射一个计算核，且 CANN out 路径与生产
对照使用同一实现、没有额外整矩阵拷贝。不以 eager 时间判定。
"""

import math

import torch
import torch_npu
import pypto

import cap_bench_lib


ROWS = 192
VOCAB_BUCKET = 131072
MODEL_VOCAB = 129280
TOL = 2e-6


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def vocab_fullprob_softmax(
    logits: pypto.Tensor((ROWS, VOCAB_BUCKET), pypto.DT_FP32),
    probs: pypto.Tensor((ROWS, VOCAB_BUCKET), pypto.DT_FP32),
):
    pypto.set_vec_tile_shapes(1, 4096)
    probs[:] = pypto.softmax(logits, -1)


def build():
    """捕获闭包只调用算子；测试数据构造与数值检查均在捕获外。

    PTO tile 按六个 FP32 buffer 估算为 96 KiB；tile 不切断归一化域。
    即使输入只读一次、输出只写一次，也有 192 MiB 设备流量。
    """
    torch.npu.set_device(0)
    torch.manual_seed(0)
    device = torch.device("npu:0")
    shape = (ROWS, VOCAB_BUCKET)

    logits = torch.randn(shape, dtype=torch.float32, device=device)
    logits[:, MODEL_VOCAB:].fill_(float("-inf"))
    logits[0, :MODEL_VOCAB].zero_()
    logits[1, 5] = 14.0
    logits[2, MODEL_VOCAB - 1] = 14.0
    logits[3, :MODEL_VOCAB].add_(80.0)

    probs_pto = torch.empty_like(logits)
    probs_cann = torch.empty_like(logits)
    cann_softmax_out = torch.ops.aten._softmax.out

    def pto_fn():
        vocab_fullprob_softmax(logits, probs_pto)

    def cann_fn():
        cann_softmax_out(logits, -1, False, out=probs_cann)

    def check_fn():
        probs_pto.fill_(float("nan"))
        probs_cann.fill_(float("nan"))
        pto_fn()
        cann_fn()
        maxdiff = (probs_pto - probs_cann).abs().amax().item()
        return maxdiff if math.isfinite(maxdiff) else float("inf")

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=TOL)
