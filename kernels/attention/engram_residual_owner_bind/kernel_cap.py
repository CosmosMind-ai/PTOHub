import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""kernel_cap.py — engram_residual_owner_bind 的单流 replay A/B。"""

import os

import torch
import torch_npu
import pypto

import cap_bench_lib


T = int(os.environ.get("ENGRAM_CAPTURE_T", "192"))
H = 5120
EPS = 1e-6
TOL = 0.02

if T not in (6, 24, 96, 192):
    raise ValueError("ENGRAM_CAPTURE_T must be 6, 24, 96, or 192")


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def consume_p(
    landing: pypto.Tensor((T, H), pypto.DT_BF16),
    weight: pypto.Tensor((H,), pypto.DT_BF16),
    output: pypto.Tensor((T, H), pypto.DT_BF16),
):
    pypto.set_vec_tile_shapes(2, 1280)
    output[:] = pypto.rms_norm(landing, weight, epsilon=EPS)


def build():
    """两张图共享固定地址，只允许串行 replay。

    在本复现中，消费者是 landing 的唯一读者。生产中必须确认
    消费者读完后才允许覆盖或回收 landing；若有跨流读者，还须
    保留其设备依赖。不能证明最后一次读取已完成时，不删拷贝。
    """
    torch.npu.set_device(0)
    generator = torch.Generator(device="cpu").manual_seed(0)
    shape = (T, H)

    def sample(sample_shape):
        return (
            torch.randint(-4, 5, sample_shape, generator=generator)
            .to(torch.bfloat16)
            .mul_(0.125)
            .npu()
        )

    def buffer():
        return torch.zeros(shape, dtype=torch.bfloat16).npu()

    tap_now, tap_prev, tap_old = (sample(shape) for _ in range(3))
    tap_weights = tuple(sample((1, H)) for _ in range(3))
    residual = sample(shape)
    norm_weight = (1.0 + sample((H,))).contiguous()

    accum = buffer()
    term = buffer()
    staging = buffer()
    landing = buffer()
    output = buffer()

    def shortconv_residual_into(destination):
        """输入是查表后的 tap；每次 replay 都重算三抽头和残差。

        样本是 1/8 的倍数，每个乘积及部分和都是 1/64 的倍数。
        最终分子绝对值不超过 80，所以本组数据的 BF16 中间值
        均可精确表示，不会引入相对 FP32 参考的额外舍入误差。
        """
        torch.mul(tap_now, tap_weights[0], out=accum)
        torch.mul(tap_prev, tap_weights[1], out=term)
        torch.add(accum, term, out=accum)
        torch.mul(tap_old, tap_weights[2], out=term)
        torch.add(accum, term, out=accum)
        torch.add(accum, residual, out=destination)

    def pto_fn():
        shortconv_residual_into(landing)
        consume_p(landing, norm_weight, output)

    def cann_fn():
        shortconv_residual_into(staging)
        landing.copy_(staging)
        consume_p(landing, norm_weight, output)

    def check_fn():
        """捕获外验证 BF16 边界必须逐元素相等，并检查消费者输出。"""
        ref_landing = (
            tap_now.float() * tap_weights[0].float()
            + tap_prev.float() * tap_weights[1].float()
            + tap_old.float() * tap_weights[2].float()
            + residual.float()
        ).to(torch.bfloat16)
        ref_output = torch_npu.npu_rms_norm(
            ref_landing, norm_weight, epsilon=EPS
        )[0].float()

        def check_path(run):
            staging.fill_(float("nan"))
            landing.fill_(float("nan"))
            output.fill_(float("nan"))
            run()
            boundary_ok = (landing == ref_landing).all()
            output_diff = (output.float() - ref_output).abs().max()
            return boundary_ok, output_diff

        direct_ok, direct_diff = check_path(pto_fn)
        staged_ok, staged_diff = check_path(cann_fn)
        maxdiff = torch.maximum(direct_diff, staged_diff).item()
        if not (direct_ok & staged_ok).item() or maxdiff != maxdiff:
            return float("inf")
        return maxdiff

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=TOL)
