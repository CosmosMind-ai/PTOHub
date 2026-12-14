import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""hbg_engram_window_parity — FULL_DECODE_ONLY, T=6/24/96, H=5120.

两张生产图各走一步：偶图 A→B，奇图 B→A。用转置 FIR 保存三个
FP32 部分和，而不是滚动复制三帧历史。每步仍计算四个 tap；
没有设备侧 parity 判断、查表或跨步状态 copy。

接入契约：engram_shortconv_state_emit 的当前步 payload 直接绑定到 x。
本文件采用 stride=1、dilation=1、无 bias 的四 tap depthwise 尾段：
最老 tap 先累加，卷积先落 BF16，再做 BF16 residual add。接生产前须确认
真实尾段的 tap 顺序、舍入边界和状态语义；不能把旧历史 ABI 直接当作部分和。

自包含 CANN 基线使用 NPU copy_ + grouped conv2d + out=add，不冒充未提供
的生产专用算子。正式验收应将该基线换成生产捕获区的原尾段。

每个 verdict 计一对连续步，避免 harness 捕获到同一张图反复执行。
因此单步均值是报告值 / 2；20 us/步对应 40 us/对，不代表任一单相延迟。
"""

import math

import torch
import torch.nn.functional as F
import torch_npu
import pypto

import cap_bench_lib


H = 5120
CAPTURE_ROWS = (6, 24, 96)
TOL = 0.015625


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def shortconv_6(
    x: pypto.Tensor((6, H), pypto.DT_BF16),
    residual: pypto.Tensor((6, H), pypto.DT_BF16),
    w3: pypto.Tensor((1, H), pypto.DT_FP32),
    w2: pypto.Tensor((1, H), pypto.DT_FP32),
    w1: pypto.Tensor((1, H), pypto.DT_FP32),
    w0: pypto.Tensor((1, H), pypto.DT_FP32),
    delay3: pypto.Tensor((6, H), pypto.DT_FP32),
    delay2: pypto.Tensor((6, H), pypto.DT_FP32),
    delay1: pypto.Tensor((6, H), pypto.DT_FP32),
    next3: pypto.Tensor((6, H), pypto.DT_FP32),
    next2: pypto.Tensor((6, H), pypto.DT_FP32),
    next1: pypto.Tensor((6, H), pypto.DT_FP32),
    out: pypto.Tensor((6, H), pypto.DT_BF16),
):
    pypto.set_vec_tile_shapes(2, 640)
    xf = pypto.cast(x, pypto.DT_FP32)
    next3[:] = pypto.mul(xf, w3)
    next2[:] = pypto.add(delay3, pypto.mul(xf, w2))
    next1[:] = pypto.add(delay2, pypto.mul(xf, w1))
    conv = pypto.cast(pypto.add(delay1, pypto.mul(xf, w0)), pypto.DT_BF16)
    out[:] = pypto.cast(
        pypto.add(pypto.cast(conv, pypto.DT_FP32),
                  pypto.cast(residual, pypto.DT_FP32)),
        pypto.DT_BF16,
    )


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def shortconv_24(
    x: pypto.Tensor((24, H), pypto.DT_BF16),
    residual: pypto.Tensor((24, H), pypto.DT_BF16),
    w3: pypto.Tensor((1, H), pypto.DT_FP32),
    w2: pypto.Tensor((1, H), pypto.DT_FP32),
    w1: pypto.Tensor((1, H), pypto.DT_FP32),
    w0: pypto.Tensor((1, H), pypto.DT_FP32),
    delay3: pypto.Tensor((24, H), pypto.DT_FP32),
    delay2: pypto.Tensor((24, H), pypto.DT_FP32),
    delay1: pypto.Tensor((24, H), pypto.DT_FP32),
    next3: pypto.Tensor((24, H), pypto.DT_FP32),
    next2: pypto.Tensor((24, H), pypto.DT_FP32),
    next1: pypto.Tensor((24, H), pypto.DT_FP32),
    out: pypto.Tensor((24, H), pypto.DT_BF16),
):
    pypto.set_vec_tile_shapes(2, 640)
    xf = pypto.cast(x, pypto.DT_FP32)
    next3[:] = pypto.mul(xf, w3)
    next2[:] = pypto.add(delay3, pypto.mul(xf, w2))
    next1[:] = pypto.add(delay2, pypto.mul(xf, w1))
    conv = pypto.cast(pypto.add(delay1, pypto.mul(xf, w0)), pypto.DT_BF16)
    out[:] = pypto.cast(
        pypto.add(pypto.cast(conv, pypto.DT_FP32),
                  pypto.cast(residual, pypto.DT_FP32)),
        pypto.DT_BF16,
    )


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def shortconv_96(
    x: pypto.Tensor((96, H), pypto.DT_BF16),
    residual: pypto.Tensor((96, H), pypto.DT_BF16),
    w3: pypto.Tensor((1, H), pypto.DT_FP32),
    w2: pypto.Tensor((1, H), pypto.DT_FP32),
    w1: pypto.Tensor((1, H), pypto.DT_FP32),
    w0: pypto.Tensor((1, H), pypto.DT_FP32),
    delay3: pypto.Tensor((96, H), pypto.DT_FP32),
    delay2: pypto.Tensor((96, H), pypto.DT_FP32),
    delay1: pypto.Tensor((96, H), pypto.DT_FP32),
    next3: pypto.Tensor((96, H), pypto.DT_FP32),
    next2: pypto.Tensor((96, H), pypto.DT_FP32),
    next1: pypto.Tensor((96, H), pypto.DT_FP32),
    out: pypto.Tensor((96, H), pypto.DT_BF16),
):
    pypto.set_vec_tile_shapes(2, 640)
    xf = pypto.cast(x, pypto.DT_FP32)
    next3[:] = pypto.mul(xf, w3)
    next2[:] = pypto.add(delay3, pypto.mul(xf, w2))
    next1[:] = pypto.add(delay2, pypto.mul(xf, w1))
    conv = pypto.cast(pypto.add(delay1, pypto.mul(xf, w0)), pypto.DT_BF16)
    out[:] = pypto.cast(
        pypto.add(pypto.cast(conv, pypto.DT_FP32),
                  pypto.cast(residual, pypto.DT_FP32)),
        pypto.DT_BF16,
    )


def bind_pto_step(kernel, x, residual, weights, src, dst, out):
    """绑定调用方持久张量。生产分别捕获两个绑定，replay 后翻转 parity。

    复用 slot 前，只给下一张图的读 bank 写该行的初态；另一 bank 对应行
    会被下一步全覆盖。复用须排在旧请求最后一次使用之后、新请求首次
    replay 之前。同一实例按流有序推进；暂停后还要恢复的行不能当 padding。
    """
    args = (x, residual, *weights, *src, *dst, out)

    def step():
        kernel(*args)

    return step


def bind_cann_step(x, residual, weight, src, dst, out):
    old_tail = src[:, :, :, 1:]
    next_head = dst[:, :, :, :3]
    next_token = dst[:, :, 0, 3]

    def step():
        next_head.copy_(old_tail)
        next_token.copy_(x)
        conv = F.conv2d(dst, weight, groups=H).view_as(out)
        torch.add(conv, residual, out=out)

    return step


def build(rows=24):
    torch.npu.set_device(0)
    generator = torch.Generator(device="cpu").manual_seed(4100 + rows)
    kernel = {6: shortconv_6, 24: shortconv_24, 96: shortconv_96}[rows]

    def sample(shape, scale):
        return (
            torch.randn(shape, generator=generator)
            .mul_(scale)
            .to(torch.bfloat16)
            .npu()
        )

    def empty(dtype, shape=(rows, H)):
        return torch.empty(shape, dtype=dtype, device="npu")

    weight = sample((H, 1, 1, 4), 0.25)
    weights = tuple(
        weight[:, 0, 0, tap].float().reshape(1, H).contiguous()
        for tap in range(4)
    )
    w3, w2, w1, _ = weights

    inputs = tuple(sample((rows, H), 0.5) for _ in range(2))
    residuals = tuple(sample((rows, H), 0.5) for _ in range(2))
    pto_out = tuple(empty(torch.bfloat16) for _ in range(2))
    cann_out = tuple(empty(torch.bfloat16) for _ in range(2))
    state = tuple(
        tuple(empty(torch.float32) for _ in range(3)) for _ in range(2)
    )
    window = tuple(empty(torch.bfloat16, (rows, H, 1, 4)) for _ in range(2))
    prefix = sample((rows, H, 3), 0.5)

    def partials(history):
        oldest = history[:, :, 0].float()
        middle = history[:, :, 1].float()
        newest = history[:, :, 2].float()
        return (
            newest * w3,
            middle * w3 + newest * w2,
            (oldest * w3 + middle * w2) + newest * w1,
        )

    def seed_rows(parity, slots, history):
        window[parity][slots, :, 0, 0].zero_()
        window[parity][slots, :, 0, 1:].copy_(history)
        for plane, value in zip(state[parity], partials(history)):
            plane[slots].copy_(value)

    def reset():
        for bank in state:
            for plane in bank:
                plane.zero_()
        for bank in window:
            bank.zero_()
        seed_rows(0, slice(None), prefix)

    reset()

    pto_even, pto_odd = (
        bind_pto_step(
            kernel, inputs[phase], residuals[phase], weights,
            state[phase], state[1 - phase], pto_out[phase],
        )
        for phase in (0, 1)
    )
    cann_even, cann_odd = (
        bind_cann_step(
            inputs[phase], residuals[phase], weight,
            window[phase], window[1 - phase], cann_out[phase],
        )
        for phase in (0, 1)
    )

    def pto_fn():
        pto_even()
        pto_odd()

    def cann_fn():
        cann_even()
        cann_odd()

    def check_fn():
        """计时外逐步对拍；在两种 parity 上复用不同的槽。"""
        reset()
        pto_steps = (pto_even, pto_odd)
        cann_steps = (cann_even, cann_odd)
        errors = []
        for step in range(10):
            phase = step & 1
            if step in (2, 3, 6, 7):
                slot = (0, rows - 1, 1, rows - 2)[(2, 3, 6, 7).index(step)]
                history = (
                    torch.zeros_like(prefix[slot:slot + 1])
                    if step < 6 else sample((1, H, 3), 0.5)
                )
                seed_rows(phase, slice(slot, slot + 1), history)

            inputs[phase].copy_(sample((rows, H), 0.5))
            residuals[phase].copy_(sample((rows, H), 0.5))
            pto_steps[phase]()
            cann_steps[phase]()

            errors.append(
                (pto_out[phase].float() - cann_out[phase].float()).abs().amax()
            )
            expected = partials(window[1 - phase][:, :, 0, 1:])
            for actual, reference in zip(state[1 - phase], expected):
                errors.append((actual - reference).abs().amax())

        maxdiff = torch.stack(errors).amax().item()
        reset()
        return maxdiff if math.isfinite(maxdiff) else float("inf")

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    for rows in CAPTURE_ROWS:
        pto_fn, cann_fn, check_fn = build(rows)
        maxdiff = check_fn()
        cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=TOL)
