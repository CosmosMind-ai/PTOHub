import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""kernel_cap.py — FULL_DECODE_ONLY 的 engram_state_bank_swap 双步候选。

每次运行只测一个静态档：ENGRAM_T=24（默认）或 ENGRAM_T=96。
具体化为三抽头逐通道 shortconv：两帧 BF16 历史，FP32 积累，BF16 输出。
每个 bank 有两个连续的 [T, 5120] 平面，分别保存较旧帧和较新帧。

一个计时样本依次执行 A→B、B→A；两次调用的地址均在捕获前确定。
第二步实际消费第一步写出的历史。未激活行保留源 bank 的两帧，
而不是跳过目的 bank 的写入。输入约定为有限 BF16 激活。
80 us 是两步合计的待测筛选线，不是单步目标或实测结果。
"""
import os

import torch
import torch_npu
import pypto

import cap_bench_lib


T = int(os.environ.get("ENGRAM_T", "24"))
H = 5120
if T not in (24, 96):
    raise ValueError("ENGRAM_T must be 24 or 96")


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def shortconv_step(
    older: pypto.Tensor((T, H), pypto.DT_BF16),
    newer: pypto.Tensor((T, H), pypto.DT_BF16),
    token: pypto.Tensor((T, H), pypto.DT_BF16),
    active: pypto.Tensor((T, 1), pypto.DT_FP32),
    weight_old: pypto.Tensor((1, H), pypto.DT_FP32),
    weight_new: pypto.Tensor((1, H), pypto.DT_FP32),
    weight_token: pypto.Tensor((1, H), pypto.DT_FP32),
    dst_old: pypto.Tensor((T, H), pypto.DT_BF16),
    dst_new: pypto.Tensor((T, H), pypto.DT_BF16),
    output: pypto.Tensor((T, H), pypto.DT_BF16),
):
    pypto.set_vec_tile_shapes(4, 640)
    hist_old = pypto.cast(older, pypto.DT_FP32)
    hist_new = pypto.cast(newer, pypto.DT_FP32)
    current = pypto.cast(token, pypto.DT_FP32)
    inactive = pypto.add(pypto.mul(active, -1.0), 1.0)

    next_old = pypto.add(pypto.mul(hist_new, active),
                         pypto.mul(hist_old, inactive))
    next_new = pypto.add(pypto.mul(current, active),
                         pypto.mul(hist_new, inactive))
    history_sum = pypto.add(pypto.mul(hist_old, weight_old),
                            pypto.mul(hist_new, weight_new))
    conv = pypto.add(history_sum, pypto.mul(current, weight_token))

    dst_old[:] = pypto.cast(next_old, pypto.DT_BF16)
    dst_new[:] = pypto.cast(next_new, pypto.DT_BF16)
    output[:] = pypto.cast(pypto.mul(conv, active), pypto.DT_BF16)


def build():
    torch.npu.set_device(0)
    torch.manual_seed(1729)
    device = torch.device("npu:0")
    bf16 = torch.bfloat16

    def sample(*shape):
        return torch.randn(shape, dtype=bf16, device=device)

    seed_bank = sample(2, T, H)
    first_token = sample(T, H)
    second_token = sample(T, H)
    weights = tuple(sample(1, H).float() for _ in range(3))

    slots = torch.arange(T, device=device).reshape(T, 1)
    first_live = slots.remainder(4) < 2
    second_live = slots.remainder(2) == 0
    first_mask = first_live.float()
    second_mask = second_live.float()

    def bank():
        storage = torch.empty_like(seed_bank)
        return storage[0], storage[1]

    def outputs():
        return torch.empty_like(first_token), torch.empty_like(second_token)

    pto_a, pto_b = bank(), bank()
    ref_a, ref_b = bank(), bank()
    pto_first, pto_second = outputs()
    ref_first, ref_second = outputs()
    conv_buf = torch.empty((T, H), dtype=torch.float32, device=device)
    zero = torch.zeros((), dtype=bf16, device=device)

    def reset():
        for planes in (pto_a, ref_a):
            planes[0].copy_(seed_bank[0])
            planes[1].copy_(seed_bank[1])
        for planes in (pto_b, ref_b):
            planes[0].fill_(17)
            planes[1].fill_(-19)

    def cann_step(source, token, live, dest, output):
        torch.mul(source[0], weights[0], out=conv_buf)
        conv_buf.addcmul_(source[1], weights[1])
        conv_buf.addcmul_(token, weights[2])
        torch.where(live, conv_buf.to(bf16), zero, out=output)
        torch.where(live, source[1], source[0], out=dest[0])
        torch.where(live, token, source[1], out=dest[1])

    def pto_fn():
        shortconv_step(*pto_a, first_token, first_mask, *weights,
                       *pto_b, pto_first)
        shortconv_step(*pto_b, second_token, second_mask, *weights,
                       *pto_a, pto_second)

    def cann_fn():
        cann_step(ref_a, first_token, first_live, ref_b, ref_first)
        cann_step(ref_b, second_token, second_live, ref_a, ref_second)

    def check_fn():
        reset()
        pto_fn()
        cann_fn()
        actual = (*pto_b, *pto_a, pto_first, pto_second)
        expected = (*ref_b, *ref_a, ref_first, ref_second)
        errors = [(got.float() - want.float()).abs().amax()
                  for got, want in zip(actual, expected)]
        maxdiff = torch.stack(errors).amax().item()
        reset()
        return maxdiff

    reset()
    return pto_fn, cann_fn, check_fn


def main():
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=0.02)


if __name__ == "__main__":
    main()
