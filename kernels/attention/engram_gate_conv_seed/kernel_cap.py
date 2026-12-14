import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""engram_gate_conv_seed: 四 tap、逐通道、无 bias 的当前步因果互相关。"""

import torch
import torch.nn.functional as F
import torch_npu
import pypto

import cap_bench_lib


TOKENS = 24
HIDDEN = 5120
TAPS = 4
TOL = 0.008


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def gate_conv_seed(
    value: pypto.Tensor((24, 5120), pypto.DT_BF16),
    gate: pypto.Tensor((24, 5120), pypto.DT_BF16),
    history: pypto.Tensor((72, 5120), pypto.DT_BF16),
    weights: pypto.Tensor((4, 5120), pypto.DT_BF16),
    result: pypto.Tensor((96, 5120), pypto.DT_BF16),
):
    pypto.set_vec_tile_shapes(1, 640)

    oldest = history[0:24, :]
    middle = history[24:48, :]
    newest = history[48:72, :]

    current = pypto.cast(
        pypto.mul(pypto.cast(value, pypto.DT_FP32),
                  pypto.cast(gate, pypto.DT_FP32)),
        pypto.DT_BF16,
    )

    acc0 = pypto.mul(pypto.cast(oldest, pypto.DT_FP32),
                     pypto.cast(weights[0:1, :], pypto.DT_FP32))
    acc1 = pypto.add(
        acc0,
        pypto.mul(pypto.cast(middle, pypto.DT_FP32),
                  pypto.cast(weights[1:2, :], pypto.DT_FP32)),
    )
    acc2 = pypto.add(
        acc1,
        pypto.mul(pypto.cast(newest, pypto.DT_FP32),
                  pypto.cast(weights[2:3, :], pypto.DT_FP32)),
    )
    acc3 = pypto.add(
        acc2,
        pypto.mul(pypto.cast(current, pypto.DT_FP32),
                  pypto.cast(weights[3:4, :], pypto.DT_FP32)),
    )

    result[0:24, :] = pypto.cast(acc3, pypto.DT_BF16)
    result[24:48, :] = middle
    result[48:72, :] = newest
    result[72:96, :] = current


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)
    opts = {"device": "npu:0", "dtype": torch.bfloat16}

    value = torch.randn((TOKENS, HIDDEN), **opts)
    gate = torch.rand((TOKENS, HIDDEN), **opts)
    history = torch.randn(((TAPS - 1) * TOKENS, HIDDEN), **opts)
    conv_weight = torch.empty((HIDDEN, 1, TAPS), **opts).uniform_(-0.25, 0.25)
    weights = conv_weight[:, 0, :].transpose(0, 1).contiguous()

    pto_result = torch.empty((TAPS * TOKENS, HIDDEN), **opts)
    pto_output = pto_result[:TOKENS]
    pto_state = pto_result[TOKENS:]

    cann_current = torch.empty_like(value)
    cann_window = torch.empty_like(pto_result)
    cann_state = torch.empty_like(history)
    window_tail = cann_window[TOKENS:]
    conv_input = cann_window.view(TAPS, TOKENS, HIDDEN).permute(1, 2, 0)

    def pto_fn():
        gate_conv_seed(value, gate, history, weights, pto_result)

    def cann_fn():
        torch.mul(value, gate, out=cann_current)
        torch.cat((history, cann_current), dim=0, out=cann_window)
        output = F.conv1d(conv_input, conv_weight, groups=HIDDEN)
        cann_state.copy_(window_tail)
        return output

    def check_fn():
        pto_result.fill_(float("nan"))
        cann_state.fill_(float("nan"))
        pto_fn()
        ref = cann_fn().squeeze(-1)
        output_diff = (pto_output.float() - ref.float()).abs().amax()
        valid = torch.isfinite(output_diff) & torch.eq(pto_state, cann_state).all()
        error = torch.where(valid, output_diff,
                            torch.full_like(output_diff, float("inf")))
        return error.item()

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=TOL)
