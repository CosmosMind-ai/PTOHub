import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""kernel_cap.py — FULL_DECODE_ONLY 下的 candidate_cdf_normalize。

每次进程只测一个静态档：CDF_T=24、96 或 192，默认 192。
输入为已按候选顺序连续物化的 FP16 非负有限权重，每行至少一个正权重；
输出为同形状 FP32 CDF。不排序、不抽样、不改变零权重的语义。

按档读取 CAP_BENCH：仅当数值通过、capturable=1、cann_us >= 10
且 2 * pto_us <= cann_us 时保留。未达门槛的档继续使用 CANN。
"""
import os

import torch
import torch_npu
import pypto

import cap_bench_lib


TOKENS = int(os.environ.get("CDF_T", "192"))
if TOKENS not in (24, 96, 192):
    raise ValueError("CDF_T must be 24, 96, or 192")


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def candidate_cdf_normalize(
    weights: pypto.Tensor((TOKENS, 16), pypto.DT_FP16),
    prefix_basis: pypto.Tensor((16, 16), pypto.DT_FP16),
    output: pypto.Tensor((TOKENS, 16), pypto.DT_FP32),
):
    pypto.set_cube_tile_shapes([16, 16], [128, 128], [128, 128], False)
    pypto.set_vec_tile_shapes(8, 16)
    prefix = pypto.matmul(weights, prefix_basis, pypto.DT_FP32)
    output[:] = pypto.div(prefix, prefix[:, 15:16])


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)

    host_weights = torch.rand((TOKENS, 16), dtype=torch.float32).half()
    host_weights[:, 0].clamp_(min=2**-10)
    host_weights[0].zero_()
    host_weights[0, 15] = 1
    host_weights[1].zero_()
    host_weights[1, 0] = 1
    host_weights[2].fill_(65504)
    host_weights[3, 1::2] = 0
    weights = host_weights.npu()

    # basis[i, j] = 1 iff i <= j；它与 replay 的输入值无关。
    prefix_basis = torch.ones((16, 16), dtype=torch.float16).triu().npu()
    output_pto = torch.full_like(weights, float("nan"), dtype=torch.float32)
    output_cann = torch.empty_like(output_pto)
    prefix_cann = torch.empty_like(output_pto)
    tail_cann = prefix_cann[:, 15:16]

    def pto_fn():
        candidate_cdf_normalize(weights, prefix_basis, output_pto)

    def cann_fn():
        torch.cumsum(weights, dim=1, dtype=torch.float32, out=prefix_cann)
        torch.div(prefix_cann, tail_cann, out=output_cann)

    def check_fn():
        pto_fn()
        cann_fn()
        maxdiff = (output_pto - output_cann).abs().amax()
        torch.npu.synchronize()
        return maxdiff.item()

    return pto_fn, cann_fn, check_fn


def main():
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=2e-6)


if __name__ == "__main__":
    main()
