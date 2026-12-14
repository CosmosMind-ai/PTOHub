import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""MLA query-only RoPE + layout store, bench only.

默认 T=24；设置 MLA_QROT_T=96 测另一档。
未设置 MLA_QROT_CASE 时使用合成输入和 Torch/NPU 对照，仅用于冒烟。
设置后读取 manifest.json、inputs.pt 和 production.pt；出错不回退。

生产对照须来自 vllm_ascend/worker/model_runner_v1.py 中
NPUModelRunner.execute_model 下实际调用的 MLA query 支路。
production.pt 的 forward(query, cosine, sine, output) 须直接写 output，
不得为导出而额外插入拷贝或改写原算子链。

18 us 是生产捕获预算，不是实测。仅生产截取档可用于保留判定：
capturable=1、maxdiff < 0.02 且 pto_us <= 0.997 * cann_us。
"""

import json
import math
import os
from pathlib import Path

import torch
import torch_npu
import pypto

import cap_bench_lib


TOKENS = int(os.environ.get("MLA_QROT_T", "24"))
HEADS = 64
WIDTH = 512
ROPE = 64
HALF = ROPE // 2
SUFFIX = WIDTH - ROPE
TOKEN_BLOCK = 24
TOL = 0.02

ABI = "bf16_t64h512_suffix448_halfsplit_to_h64t64"
STAGES = ("slice_materialize", "query_rope", "layout_store")

if TOKENS not in (24, 96):
    raise ValueError("MLA_QROT_T 必须为 24 或 96")


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def qrot_direct(
    query: pypto.Tensor((TOKENS, HEADS * WIDTH), pypto.DT_BF16),
    cosine: pypto.Tensor((TOKENS, ROPE), pypto.DT_BF16),
    sine: pypto.Tensor((TOKENS, ROPE), pypto.DT_BF16),
    output: pypto.Tensor((HEADS * TOKENS, ROPE), pypto.DT_BF16),
):
    pypto.set_vec_tile_shapes(8, HALF)
    for block_idx in pypto.loop(TOKENS // TOKEN_BLOCK):
        token_base = block_idx * TOKEN_BLOCK
        for head_idx in pypto.loop(HEADS):
            query_base = head_idx * WIDTH + SUFFIX
            output_base = head_idx * TOKENS + token_base

            query_lo = pypto.cast(
                pypto.view(query, [TOKEN_BLOCK, HALF], [token_base, query_base]),
                pypto.DT_FP32,
            )
            query_hi = pypto.cast(
                pypto.view(
                    query, [TOKEN_BLOCK, HALF], [token_base, query_base + HALF]
                ),
                pypto.DT_FP32,
            )
            cosine_lo = pypto.cast(
                pypto.view(cosine, [TOKEN_BLOCK, HALF], [token_base, 0]),
                pypto.DT_FP32,
            )
            cosine_hi = pypto.cast(
                pypto.view(cosine, [TOKEN_BLOCK, HALF], [token_base, HALF]),
                pypto.DT_FP32,
            )
            sine_lo = pypto.cast(
                pypto.view(sine, [TOKEN_BLOCK, HALF], [token_base, 0]),
                pypto.DT_FP32,
            )
            sine_hi = pypto.cast(
                pypto.view(sine, [TOKEN_BLOCK, HALF], [token_base, HALF]),
                pypto.DT_FP32,
            )

            rotated_lo = pypto.sub(
                pypto.mul(query_lo, cosine_lo), pypto.mul(query_hi, sine_lo)
            )
            rotated_hi = pypto.add(
                pypto.mul(query_hi, cosine_hi), pypto.mul(query_lo, sine_hi)
            )
            pypto.assemble(
                pypto.cast(rotated_lo, pypto.DT_BF16), [output_base, 0], output
            )
            pypto.assemble(
                pypto.cast(rotated_hi, pypto.DT_BF16), [output_base, HALF], output
            )


def _validate_manifest(manifest):
    if manifest.get("T") != TOKENS or manifest.get("abi") != ABI:
        raise ValueError("生产截取的档位或 ABI 不匹配")
    if not manifest.get("commit") or ":" not in manifest.get("callsite", ""):
        raise ValueError("缺少生产 commit 或 MLA 文件:符号")
    for key in ("production_chain", "extracted_chain"):
        observed = []
        for task in manifest.get(key, ()):
            stage = task.get("stage")
            if stage not in STAGES or not task.get("op"):
                raise ValueError(f"{key} 包含无效设备任务")
            if not observed or observed[-1] != stage:
                observed.append(stage)
        if tuple(observed) != STAGES:
            raise ValueError(f"{key} 未记录完整的三段设备任务")


def _synthetic_inputs():
    generator = torch.Generator(device="cpu").manual_seed(0)
    phase = torch.randn((TOKENS, HALF), generator=generator)
    phase = torch.cat((phase, phase), dim=-1)
    return {
        "q": torch.randn(
            (TOKENS, HEADS, WIDTH), generator=generator, dtype=torch.bfloat16
        ),
        "cos": phase.cos().to(torch.bfloat16),
        "sin": phase.sin().to(torch.bfloat16),
    }


def _device_input(inputs, key, shape, device):
    tensor = inputs[key]
    if (
        tuple(tensor.shape) != shape
        or tensor.dtype != torch.bfloat16
        or tensor.device.type != "cpu"
        or not tensor.is_contiguous()
        or tensor.storage_offset() != 0
    ):
        raise ValueError(f"输入 {key} 不符合静态 ABI")
    return tensor.to(device=device)


def _synthetic_reference(query, cosine, sine, output):
    suffix = query[..., SUFFIX:].contiguous()
    suffix_fp32 = suffix.float()
    swapped = torch.cat(
        (-suffix_fp32[..., HALF:], suffix_fp32[..., :HALF]), dim=-1
    )
    rotated = (
        suffix_fp32 * cosine.float().unsqueeze(1)
        + swapped * sine.float().unsqueeze(1)
    ).to(torch.bfloat16)
    output.copy_(rotated.transpose(0, 1))


def build():
    torch.npu.set_device(0)
    device = torch.device("npu:0")
    case_path = os.environ.get("MLA_QROT_CASE")
    if case_path:
        case = Path(case_path)
        _validate_manifest(
            json.loads((case / "manifest.json").read_text(encoding="utf-8"))
        )
        inputs = torch.load(case / "inputs.pt", map_location="cpu")
        reference = torch.jit.load(
            str(case / "production.pt"), map_location=device
        ).eval()
    else:
        inputs = _synthetic_inputs()
        reference = _synthetic_reference

    query = _device_input(inputs, "q", (TOKENS, HEADS, WIDTH), device)
    cosine = _device_input(inputs, "cos", (TOKENS, ROPE), device)
    sine = _device_input(inputs, "sin", (TOKENS, ROPE), device)
    output_pto = torch.empty(
        (HEADS, TOKENS, ROPE), dtype=torch.bfloat16, device=device
    )
    output_ref = torch.empty_like(output_pto)
    query_2d = query.view(TOKENS, HEADS * WIDTH)
    output_pto_2d = output_pto.view(HEADS * TOKENS, ROPE)

    def pto_fn():
        qrot_direct(query_2d, cosine, sine, output_pto_2d)

    def cann_fn():
        reference(query, cosine, sine, output_ref)

    def check_fn():
        """全局归一化最大绝对误差，不按每个接近零的元素作除法。"""
        output_pto.fill_(float("nan"))
        output_ref.fill_(float("nan"))
        pto_fn()
        cann_fn()
        ref_fp32 = output_ref.float()
        error = (output_pto.float() - ref_fp32).abs().amax()
        scale = ref_fp32.abs().amax().clamp_min(1e-6)
        maxdiff = (error / scale).item()
        return maxdiff if math.isfinite(maxdiff) else math.inf

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=TOL)
