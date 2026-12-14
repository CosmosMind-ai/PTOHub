import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""decode_moe_weighted_tail — FULL_DECODE_ONLY 捕获候选。

默认 T=192；设置 PTO_CAPTURE_T=24 或 96 可单独测其他静态档位。
每次运行只调用一次 verdict，由 cap_bench_lib 负责捕获和 replay 计时。

本文件的数值契约：专家、共享分支和 residual 为 BF16，路由权重为
FP32；乘法、六路归约和两次尾部加法均为 FP32，最后一次写回转 BF16。
挂生产前须核对实际段的 cast 边界。本文件的 CANN 对照是同契约的
向量化 NPU 算子链；若生产使用其他实现，须用实际生产段复测。
"""
import math
import os

import torch
import torch_npu
import pypto

import cap_bench_lib


T = int(os.environ.get("PTO_CAPTURE_T", "192"))
H = 5120
TOPK = 6
if T not in (24, 96, 192):
    raise ValueError("PTO_CAPTURE_T must be 24, 96, or 192")


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def weighted_tail_p(
    expert: pypto.Tensor((T, TOPK, H), pypto.DT_BF16),
    route: pypto.Tensor((T, TOPK), pypto.DT_FP32),
    shared: pypto.Tensor((T, H), pypto.DT_BF16),
    residual: pypto.Tensor((T, H), pypto.DT_BF16),
    out: pypto.Tensor((T, H), pypto.DT_BF16),
):
    pypto.set_vec_tile_shapes(4, 1280)
    rows = pypto.reshape(expert, [T, 30720])

    acc = pypto.mul(
        pypto.cast(rows[:, 0:5120], pypto.DT_FP32), route[:, 0:1]
    )
    acc = pypto.add(
        acc, pypto.mul(
            pypto.cast(rows[:, 5120:10240], pypto.DT_FP32), route[:, 1:2]
        )
    )
    acc = pypto.add(
        acc, pypto.mul(
            pypto.cast(rows[:, 10240:15360], pypto.DT_FP32), route[:, 2:3]
        )
    )
    acc = pypto.add(
        acc, pypto.mul(
            pypto.cast(rows[:, 15360:20480], pypto.DT_FP32), route[:, 3:4]
        )
    )
    acc = pypto.add(
        acc, pypto.mul(
            pypto.cast(rows[:, 20480:25600], pypto.DT_FP32), route[:, 4:5]
        )
    )
    acc = pypto.add(
        acc, pypto.mul(
            pypto.cast(rows[:, 25600:30720], pypto.DT_FP32), route[:, 5:6]
        )
    )
    joined = pypto.add(acc, pypto.cast(shared, pypto.DT_FP32))
    result = pypto.add(joined, pypto.cast(residual, pypto.DT_FP32))
    out[:] = pypto.cast(result, pypto.DT_BF16)


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)

    def bounded_bf16(*shape):
        return torch.randn(*shape).clamp_(-2.0, 2.0).mul_(0.5).bfloat16().npu()

    expert = bounded_bf16(T, TOPK, H)
    shared = bounded_bf16(T, H)
    residual = bounded_bf16(T, H)

    route_host = torch.rand(T, TOPK, dtype=torch.float32)
    route_host.div_(route_host.sum(dim=1, keepdim=True))
    route_host[0].zero_()
    route_host[0, TOPK - 1] = 1.0
    route_host[1].zero_()
    route = route_host.npu()
    route_3d = route.view(T, TOPK, 1)

    device = expert.device
    out_pto = torch.empty((T, H), device=device, dtype=torch.bfloat16)
    out_cann = torch.empty_like(out_pto)
    products = torch.empty((T, TOPK, H), device=device, dtype=torch.float32)
    routed = torch.empty((T, H), device=device, dtype=torch.float32)
    joined = torch.empty_like(routed)
    result = torch.empty_like(routed)

    def pto_fn():
        weighted_tail_p(expert, route, shared, residual, out_pto)

    def cann_fn():
        torch.mul(expert, route_3d, out=products)
        torch.sum(products, dim=1, out=routed)
        torch.add(routed, shared, out=joined)
        torch.add(joined, residual, out=result)
        out_cann.copy_(result)

    def check_fn():
        pto_fn()
        cann_fn()
        maxdiff = (out_pto.float() - out_cann.float()).abs().amax().item()
        return maxdiff if math.isfinite(maxdiff) else math.inf

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=0.015625)
