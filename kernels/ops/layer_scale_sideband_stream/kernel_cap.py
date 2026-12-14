import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""40-layer per-token scale handoff replay; INT8 consumer ABI fixture."""

import math

import torch
import torch_npu
import pypto

import cap_bench_lib


LAYERS = 40
T = 192
H = 5120
N = 128
HALF = T // 2


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def quant_direct(
    activation: pypto.Tensor((T, H), pypto.DT_BF16),
    quantized: pypto.Tensor((T, H), pypto.DT_INT8),
    native_scale: pypto.Tensor((T,), pypto.DT_FP32),
):
    pypto.set_vec_tile_shapes(1, 5120)
    values = pypto.cast(activation, pypto.DT_FP32)
    peak = pypto.reshape(pypto.amax(pypto.abs(values), -1), [T, 1])
    multiplier = pypto.mul(pypto.reciprocal(peak), 127.0)
    rounded = pypto.cast(pypto.div(peak, 127.0), pypto.DT_FP16)
    quantized[:] = pypto.quantize(values, multiplier, pypto.DT_INT8, axis=-1)
    native_scale[:] = pypto.reshape(pypto.cast(rounded, pypto.DT_FP32), [T])


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def quant_legacy(
    activation: pypto.Tensor((T, H), pypto.DT_BF16),
    quantized: pypto.Tensor((T, H), pypto.DT_INT8),
    legacy_scale: pypto.Tensor((T,), pypto.DT_FP16),
):
    pypto.set_vec_tile_shapes(1, 5120)
    values = pypto.cast(activation, pypto.DT_FP32)
    peak = pypto.reshape(pypto.amax(pypto.abs(values), -1), [T, 1])
    multiplier = pypto.mul(pypto.reciprocal(peak), 127.0)
    rounded = pypto.cast(pypto.div(peak, 127.0), pypto.DT_FP16)
    quantized[:] = pypto.quantize(values, multiplier, pypto.DT_INT8, axis=-1)
    legacy_scale[:] = pypto.reshape(rounded, [T])


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)
    device = torch.device("npu:0")

    host_inputs = torch.randn((LAYERS, T, H), dtype=torch.bfloat16)
    host_inputs[:, :, 0] = 1.0
    inputs = host_inputs.to(device).unbind(0)
    weights = torch.randint(-8, 8, (LAYERS, H, N), dtype=torch.int8)
    weights = weights.to(device).unbind(0)
    weight_scale = torch.full((N,), 0.03125, dtype=torch.float32, device=device)

    legacy = torch.empty((T,), dtype=torch.float16, device=device)
    halves = legacy.split(HALF)
    wide = tuple(
        torch.empty((HALF,), dtype=torch.float32, device=device) for _ in halves
    )
    packed = torch.empty((T,), dtype=torch.float32, device=device)

    def make_path(direct):
        quant_bank = torch.empty(
            (2, T, H), dtype=torch.int8, device=device
        ).unbind(0)
        scale_bank = torch.empty(
            (2, T), dtype=torch.float32, device=device
        ).unbind(0)
        reader = torch.npu.Stream()
        ready = tuple(torch.npu.Event() for _ in range(LAYERS))
        retired = tuple(torch.npu.Event() for _ in range(LAYERS))
        outputs = [None] * LAYERS

        def run():
            producer = torch.npu.current_stream()
            for layer in range(LAYERS):
                slot = layer & 1
                if layer >= 2:
                    producer.wait_event(retired[layer - 2])

                if direct:
                    quant_direct(inputs[layer], quant_bank[slot], scale_bank[slot])
                else:
                    quant_legacy(inputs[layer], quant_bank[slot], legacy)
                    wide[0].copy_(halves[0])
                    wide[1].copy_(halves[1])
                    torch.cat(wide, dim=0, out=packed)
                    scale_bank[slot].copy_(packed)

                ready[layer].record(producer)
                with torch.npu.stream(reader):
                    reader.wait_event(ready[layer])
                    outputs[layer] = torch_npu.npu_quant_matmul(
                        quant_bank[slot],
                        weights[layer],
                        weight_scale,
                        pertoken_scale=scale_bank[slot],
                        output_dtype=torch.bfloat16,
                    )
                    retired[layer].record(reader)

            producer.wait_event(retired[-1])

        return run, outputs

    pto_fn, direct_outputs = make_path(True)
    cann_fn, legacy_outputs = make_path(False)

    def check_fn():
        pto_fn()
        cann_fn()
        errors = []
        probe_quant = torch.empty((T, H), dtype=torch.int8, device=device)
        probe_scale = torch.empty((T,), dtype=torch.float32, device=device)
        for layer in range(LAYERS):
            actual = direct_outputs[layer].float()
            reference = legacy_outputs[layer].float()
            errors.append((actual - reference).abs().amax())

            quant_direct(inputs[layer], probe_quant, probe_scale)
            peak = inputs[layer].float().abs().amax(dim=-1)
            expected_scale = (peak / 127.0).half().float()
            errors.append((probe_scale - expected_scale).abs().amax())

        worst = torch.stack(errors).amax().item()
        return worst if math.isfinite(worst) else math.inf

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=1e-7)
