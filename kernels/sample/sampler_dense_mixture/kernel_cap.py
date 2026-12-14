import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""kernel_cap.py — FULL_DECODE_ONLY / sampler_dense_mixture / B=24.

目标挂点：vllm/v1/sample/ops/topk_topp_sampler.py 的概率采样入口。
仅替换部署分支中实际存在的“双路 temperature → 两次 softmax → 概率加权和”；
输出绑定原概率消费者的输入，不再过一次 softmax。不替换普通单路采样。
若该段不在生产捕获图内，或部署分支没有双分布调用，则不计作生产挂点。

本档假设 sampler rank 已持有完整连续词表（Vlocal=129280，无 padding）。
两路各自在整行上归一化；不能直接用于尚未合并的 TP 词表分片。
温度是正的逐请求设备输入。调用方沿用原有掩码和无效行处理策略。

筛选看整段 replay：CANN 基线段 >= 40 us、capturable=1、数值过门且
pto_us < cann_us；不将减少的 Python 调用数折算成收益。
"""
import torch
import torch_npu
import pypto

import cap_bench_lib


ROWS = 24
VLOCAL = 129280
TOL = 2e-5


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def mixture_p(
    logits_a: pypto.Tensor((ROWS, VLOCAL), pypto.DT_FP32),
    logits_b: pypto.Tensor((ROWS, VLOCAL), pypto.DT_FP32),
    temp_a: pypto.Tensor((ROWS, 1), pypto.DT_FP32),
    temp_b: pypto.Tensor((ROWS, 1), pypto.DT_FP32),
    weight_a: pypto.Tensor((ROWS, 1), pypto.DT_FP32),
    probs_out: pypto.Tensor((ROWS, VLOCAL), pypto.DT_FP32),
):
    pypto.set_vec_tile_shapes(1, 2560)
    scaled_a = pypto.div(logits_a, temp_a)
    probs_a = pypto.softmax(scaled_a, -1)
    weighted_a = pypto.mul(probs_a, weight_a)

    scaled_b = pypto.div(logits_b, temp_b)
    probs_b = pypto.softmax(scaled_b, -1)
    ones = pypto.full((ROWS, 1), 1.0, pypto.DT_FP32)
    weight_b = pypto.sub(ones, weight_a)
    probs_out[:] = pypto.add(weighted_a, pypto.mul(probs_b, weight_b))


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)
    device = torch.device("npu:0")
    opts = {"device": device, "dtype": torch.float32}

    logits_a = torch.randn((ROWS, VLOCAL), **opts)
    logits_b = torch.randn_like(logits_a)
    temp_a = torch.linspace(0.7, 1.6, ROWS, **opts).reshape(ROWS, 1)
    temp_b = torch.linspace(1.5, 0.8, ROWS, **opts).reshape(ROWS, 1)
    weight_a = torch.linspace(0.0, 1.0, ROWS, **opts).reshape(ROWS, 1)

    # 两路峰值错开，覆盖端点和内部权重，避免近均匀分布掩盖混错域。
    logits_a[:, 17].fill_(11.0)
    logits_b[:, VLOCAL - 19].fill_(12.0)

    out_pto = torch.empty_like(logits_a)
    out_cann = torch.empty_like(logits_a)
    scaled_a = torch.empty_like(logits_a)
    scaled_b = torch.empty_like(logits_b)
    weight_b = torch.empty_like(weight_a)

    def pto_fn():
        mixture_p(logits_a, logits_b, temp_a, temp_b, weight_a, out_pto)

    def cann_fn():
        torch.div(logits_a, temp_a, out=scaled_a)
        torch.div(logits_b, temp_b, out=scaled_b)
        probs_a = torch.softmax(scaled_a, dim=-1)
        probs_b = torch.softmax(scaled_b, dim=-1)
        torch.sub(1.0, weight_a, out=weight_b)
        torch.mul(probs_a, weight_a, out=scaled_a)
        torch.addcmul(scaled_a, probs_b, weight_b, out=out_cann)

    def check_fn():
        pto_fn()
        cann_fn()
        maxdiff = (out_pto - out_cann).abs().amax()
        torch.npu.synchronize()
        return maxdiff.item()

    return pto_fn, cann_fn, check_fn


def main():
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=TOL)


if __name__ == "__main__":
    main()
