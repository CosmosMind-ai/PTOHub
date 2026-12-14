import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""MLA RoPE: Q/K 共享已供给的 BF16 系数，不含位置查表。"""

import math

import torch
import torch_npu
import pypto

import cap_bench_lib


TOKENS = 24
HEADS = 64
WIDTH = 64
HALF = 32
BF16_ATOL = 0.02


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def rope_pair_p(
    query: pypto.Tensor((TOKENS, HEADS, WIDTH), pypto.DT_BF16),
    key: pypto.Tensor((TOKENS, 1, WIDTH), pypto.DT_BF16),
    sin: pypto.Tensor((TOKENS, 1, WIDTH), pypto.DT_BF16),
    cos: pypto.Tensor((TOKENS, 1, WIDTH), pypto.DT_BF16),
    query_out: pypto.Tensor((TOKENS, HEADS, WIDTH), pypto.DT_BF16),
    key_out: pypto.Tensor((TOKENS, 1, WIDTH), pypto.DT_BF16),
):
    pypto.set_vec_tile_shapes(1, 32, 32)

    sin_low = pypto.view(sin, [TOKENS, 1, HALF], [0, 0, 0])
    sin_high = pypto.view(sin, [TOKENS, 1, HALF], [0, 0, HALF])
    cos_low = pypto.view(cos, [TOKENS, 1, HALF], [0, 0, 0])
    cos_high = pypto.view(cos, [TOKENS, 1, HALF], [0, 0, HALF])
    neg_sin_low = pypto.mul(sin_low, -1.0)

    query_low = pypto.view(query, [TOKENS, HEADS, HALF], [0, 0, 0])
    query_high = pypto.view(query, [TOKENS, HEADS, HALF], [0, 0, HALF])
    query_rot_low = pypto.add(
        pypto.mul(query_low, cos_low),
        pypto.mul(query_high, neg_sin_low),
    )
    query_rot_high = pypto.add(
        pypto.mul(query_high, cos_high),
        pypto.mul(query_low, sin_high),
    )
    pypto.assemble(query_rot_low, [0, 0, 0], query_out)
    pypto.assemble(query_rot_high, [0, 0, HALF], query_out)

    key_low = pypto.view(key, [TOKENS, 1, HALF], [0, 0, 0])
    key_high = pypto.view(key, [TOKENS, 1, HALF], [0, 0, HALF])
    key_rot_low = pypto.add(
        pypto.mul(key_low, cos_low),
        pypto.mul(key_high, neg_sin_low),
    )
    key_rot_high = pypto.add(
        pypto.mul(key_high, cos_high),
        pypto.mul(key_low, sin_high),
    )
    pypto.assemble(key_rot_low, [0, 0, 0], key_out)
    pypto.assemble(key_rot_high, [0, 0, HALF], key_out)


def _cann_rotate_into(source, sin, cos, target):
    low, high = source.split(HALF, dim=-1)
    sin_low, sin_high = sin.split(HALF, dim=-1)
    cos_low, cos_high = cos.split(HALF, dim=-1)
    out_low = torch.add(torch.mul(low, cos_low), torch.mul(torch.neg(high), sin_low))
    out_high = torch.add(torch.mul(high, cos_high), torch.mul(low, sin_high))
    torch.cat((out_low, out_high), dim=-1, out=target)


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)

    query = torch.randn((TOKENS, HEADS, WIDTH), dtype=torch.bfloat16).npu()
    key = torch.randn((TOKENS, 1, WIDTH), dtype=torch.bfloat16).npu()
    phase = torch.randn((TOKENS, 1, WIDTH), dtype=torch.float32)
    sin = phase.sin().to(torch.bfloat16).npu()
    cos = phase.cos().to(torch.bfloat16).npu()

    query_pto = torch.full_like(query, float("nan"))
    key_pto = torch.full_like(key, float("nan"))
    query_ref = torch.full_like(query, float("nan"))
    key_ref = torch.full_like(key, float("nan"))

    def pto_fn():
        rope_pair_p(query, key, sin, cos, query_pto, key_pto)

    def cann_fn():
        _cann_rotate_into(query, sin, cos, query_ref)
        _cann_rotate_into(key, sin, cos, key_ref)

    def check_fn():
        pto_fn()
        cann_fn()
        query_diff = (query_pto.float() - query_ref.float()).abs().amax()
        key_diff = (key_pto.float() - key_ref.float()).abs().amax()
        maxdiff = torch.maximum(query_diff, key_diff).item()
        return maxdiff if math.isfinite(maxdiff) else float("inf")

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=BF16_ATOL)
