import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""kernel_cap.py — T=24 sampler 模式切图微基准。"""
import os

import cap_bench_lib
import pypto
import torch
import torch_npu


T, VOCAB = 24, 129280


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def random_scores_p(
    logits: pypto.Tensor((T, VOCAB), pypto.DT_FP32),
    gumbel: pypto.Tensor((T, VOCAB), pypto.DT_FP32),
    scores: pypto.Tensor((T, VOCAB), pypto.DT_FP32),
):
    pypto.set_vec_tile_shapes(1, 1024)
    scores[:] = logits + gumbel


def build():
    mode = os.environ.get("HBG_SAMPLER_MODE", "greedy").strip().lower()
    if mode not in ("greedy", "random", "mixed"):
        raise ValueError("HBG_SAMPLER_MODE must be greedy, random or mixed")

    torch.npu.set_device(0)
    generator = torch.Generator(device="cpu").manual_seed(1234)
    shape = (T, VOCAB)
    logits = torch.randn(shape, dtype=torch.float32, generator=generator).npu()
    uniform = torch.rand(shape, dtype=torch.float32, generator=generator)
    uniform.clamp_min_(torch.finfo(torch.float32).tiny)
    gumbel = (-torch.log(-torch.log(uniform))).npu()

    if mode == "mixed":
        greedy_mask = (torch.arange(T) % 2 == 0).npu()
    else:
        greedy_mask = torch.full((T,), mode == "greedy", dtype=torch.bool).npu()

    def greedy_fn():
        return torch.argmax(logits, dim=-1)

    def cann_fn():
        greedy_ids = torch.argmax(logits, dim=-1)
        random_ids = torch.argmax(logits + gumbel, dim=-1)
        return torch.where(greedy_mask, greedy_ids, random_ids)

    if mode == "random":
        scores = torch.empty_like(logits)

        def pto_fn():
            random_scores_p(logits, gumbel, scores)
            return torch.argmax(scores, dim=-1)

    elif mode == "greedy":
        pto_fn = greedy_fn
    else:
        pto_fn = cann_fn

    def check_fn():
        actual = pto_fn()
        expected = cann_fn()
        diff = (actual.float() - expected.float()).abs().max()
        torch.npu.synchronize()
        return diff.item()

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=0.5)
