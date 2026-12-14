import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""kernel_cap.py: T=96、64 个 MLA 头的 attention -> projection 布局契约。"""

import torch
import torch_npu
import pypto
import cap_bench_lib


TOKENS = 96
HEADS = 64
DIM = 512
ROPE = 64
WINDOW = 128
HIDDEN = 5120
ROWS = HEADS * TOKENS
WIDTH = HEADS * DIM
ATTN_SCALE = (DIM + ROPE) ** -0.5


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def pack_head_blocks(
    native: pypto.Tensor((ROWS, DIM), pypto.DT_BF16),
    operand: pypto.Tensor((TOKENS, WIDTH), pypto.DT_BF16),
):
    pypto.set_vec_tile_shapes(4, 512)
    for head in range(HEADS):
        operand[:, head * DIM:(head + 1) * DIM] = native[
            head * TOKENS:(head + 1) * TOKENS, :
        ]


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)
    device = torch.device("npu:0")
    dtype = torch.bfloat16

    def empty(*shape):
        return torch.empty(shape, device=device, dtype=dtype)

    def normal(*shape):
        return empty(*shape).normal_()

    query = normal(TOKENS, HEADS, DIM)
    query_rope = normal(TOKENS, HEADS, ROPE)
    latent = normal(TOKENS, WINDOW, DIM)
    latent_key = latent.transpose(1, 2)
    rope_key = normal(TOKENS, WINDOW, ROPE).transpose(1, 2)

    weight = torch.randint(
        -8, 8, (WIDTH, HIDDEN), device=device, dtype=torch.int8
    )
    weight_scale = torch.full(
        (HIDDEN,), WIDTH ** -0.5 / 4, device=device, dtype=torch.float32
    )

    def make_scores():
        content = empty(TOKENS, HEADS, WINDOW)
        rotary = torch.empty_like(content)
        probabilities = torch.empty_like(content)

        def run():
            torch.bmm(query, latent_key, out=content)
            torch.bmm(query_rope, rope_key, out=rotary)
            content.add_(rotary).mul_(ATTN_SCALE)
            torch.softmax(content, dim=-1, out=probabilities)

        return run, probabilities

    def project(operand):
        activation, token_scale = torch_npu.npu_dynamic_quant(operand)
        return torch_npu.npu_quant_matmul(
            activation,
            weight,
            weight_scale,
            pertoken_scale=token_scale.reshape(TOKENS),
            output_dtype=dtype,
        )

    ref_scores, ref_probs = make_scores()
    pto_scores, pto_probs = make_scores()

    ref_native = empty(HEADS, TOKENS, DIM)
    ref_value_view = ref_native.transpose(0, 1)
    ref_operand = empty(TOKENS, WIDTH)
    ref_dense_view = ref_operand.view(TOKENS, HEADS, DIM)

    pto_operand = empty(TOKENS, WIDTH)
    direct_view = pto_operand.view(TOKENS, HEADS, DIM)

    def direct_value():
        torch.bmm(pto_probs, latent, out=direct_view)

    def negotiate():
        if direct_view.stride() == (WIDTH, DIM, 1):
            pto_scores()
            torch.npu.synchronize()
            try:
                direct_value()
                torch.npu.synchronize()
            except (NotImplementedError, RuntimeError) as exc:
                message = str(exc).lower()
                if not isinstance(exc, NotImplementedError) and not any(
                    word in message
                    for word in ("not support", "unsupported", "stride", "layout")
                ):
                    raise
            else:
                return direct_value

        native = empty(HEADS, TOKENS, DIM)
        value_view = native.transpose(0, 1)
        native_rows = native.view(ROWS, DIM)

        def packed_value():
            torch.bmm(pto_probs, latent, out=value_view)
            pack_head_blocks(native_rows, pto_operand)

        return packed_value

    pto_value = negotiate()

    def pto_fn():
        pto_scores()
        pto_value()
        return project(pto_operand)

    def cann_fn():
        ref_scores()
        torch.bmm(ref_probs, latent, out=ref_value_view)
        ref_dense_view.copy_(ref_value_view)
        return project(ref_operand)

    def check_fn():
        ref_operand.fill_(float("nan"))
        pto_operand.fill_(float("nan"))
        ref_result = cann_fn()
        pto_result = pto_fn()
        layout_error = (pto_operand.float() - ref_operand.float()).abs().amax()
        output_error = (pto_result.float() - ref_result.float()).abs().amax()
        error = torch.maximum(layout_error, output_error)
        torch.npu.synchronize()
        return error.item()

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=1e-45)
