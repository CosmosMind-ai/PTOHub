import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""engram_causal_window_join: 24 条序列 × 8 token，M=192 静态档。

本候选特化为 depthwise K=3、dilation=1、无 bias，历史尾宽为 2。
接入前须核对 checkpoint 的 shortconv 配置和 gate 布局；W4A8 不代表
这个子图也用 INT8，本候选的 gate、权重和状态接口均为 BF16。

输入输出采用 time-major 行布局：row = token * 24 + seq。历史从旧到新，
块内 token 从早到晚。gate 生产者必须直接写此布局；若生产需要重排，
必须把重排纳入 replay 对照。tail_in/tail_out 不得别名。

本文件测量子图 replay，不证明 prefill 块已被 FULL_DECODE_ONLY 路由
到生产图。只有生产图确实包含此块，才可将结果计作生产收益。
40 µs 是待测立项线；胜负由 harness 的 captured replay 判定。
"""
import math

import torch
import torch_npu
import pypto

import cap_bench_lib


SEQ = 24
BLOCK = 8
HISTORY = 2
HIDDEN = 5120
ROWS = SEQ * BLOCK
HIST_ROWS = SEQ * HISTORY
TOL = 0.0078125


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def causal_window_join(
    tail_in: pypto.Tensor((HIST_ROWS, HIDDEN), pypto.DT_BF16),
    gate: pypto.Tensor((ROWS, HIDDEN), pypto.DT_BF16),
    weight: pypto.Tensor((3, HIDDEN), pypto.DT_BF16),
    output: pypto.Tensor((ROWS, HIDDEN), pypto.DT_BF16),
    tail_out: pypto.Tensor((HIST_ROWS, HIDDEN), pypto.DT_BF16),
):
    pypto.set_vec_tile_shapes(4, 1024)

    oldest = pypto.cast(weight[0:1, :], pypto.DT_FP32)
    middle = pypto.cast(weight[1:2, :], pypto.DT_FP32)
    newest = pypto.cast(weight[2:3, :], pypto.DT_FP32)

    hist_old = pypto.cast(tail_in[0:24, :], pypto.DT_FP32)
    hist_new = pypto.cast(tail_in[24:48, :], pypto.DT_FP32)
    gate_first = pypto.cast(gate[0:24, :], pypto.DT_FP32)
    gate_second = pypto.cast(gate[24:48, :], pypto.DT_FP32)

    first = pypto.add(
        pypto.add(pypto.mul(hist_old, oldest), pypto.mul(hist_new, middle)),
        pypto.mul(gate_first, newest),
    )
    output[0:24, :] = pypto.cast(first, pypto.DT_BF16)

    second = pypto.add(
        pypto.add(pypto.mul(hist_new, oldest), pypto.mul(gate_first, middle)),
        pypto.mul(gate_second, newest),
    )
    output[24:48, :] = pypto.cast(second, pypto.DT_BF16)

    body = pypto.add(
        pypto.add(
            pypto.mul(pypto.cast(gate[0:144, :], pypto.DT_FP32), oldest),
            pypto.mul(pypto.cast(gate[24:168, :], pypto.DT_FP32), middle),
        ),
        pypto.mul(pypto.cast(gate[48:192, :], pypto.DT_FP32), newest),
    )
    output[48:192, :] = pypto.cast(body, pypto.DT_BF16)
    tail_out[:] = gate[144:192, :]


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)
    device = torch.device("npu:0")
    dtype = torch.bfloat16

    tail_in = torch.randn((HIST_ROWS, HIDDEN), device=device, dtype=dtype)
    gate = torch.randn((ROWS, HIDDEN), device=device, dtype=dtype).mul_(0.25)
    tail_in.mul_(0.25)

    weight = torch.randn((3, HIDDEN), device=device, dtype=dtype).mul_(0.25)
    conv_weight = weight.transpose(0, 1).unsqueeze(1).contiguous()

    output_pto = torch.empty_like(gate)
    output_ref = torch.empty_like(gate)
    tail_pto = torch.empty_like(tail_in)
    tail_ref = torch.empty_like(tail_in)
    joined = torch.empty((HISTORY + BLOCK, SEQ, HIDDEN), device=device, dtype=dtype)

    history_view = tail_in.view(HISTORY, SEQ, HIDDEN)
    gate_view = gate.view(BLOCK, SEQ, HIDDEN)
    conv_input = joined.permute(1, 2, 0)
    ref_output_view = output_ref.view(BLOCK, SEQ, HIDDEN)
    ref_tail_view = tail_ref.view(HISTORY, SEQ, HIDDEN)
    joined_suffix = joined[BLOCK:]

    def pto_fn():
        causal_window_join(tail_in, gate, weight, output_pto, tail_pto)

    def cann_fn():
        torch.cat((history_view, gate_view), dim=0, out=joined)
        conv_result = torch.conv1d(conv_input, conv_weight, groups=HIDDEN)
        ref_output_view.copy_(conv_result.permute(2, 0, 1))
        ref_tail_view.copy_(joined_suffix)

    def check_once():
        output_pto.fill_(float("nan"))
        tail_pto.fill_(float("nan"))
        pto_fn()
        cann_fn()

        output_diff = (output_pto.float() - output_ref.float()).abs().max().item()
        tail_diff = (tail_pto.float() - tail_ref.float()).abs().max().item()
        if not math.isfinite(output_diff) or tail_diff != 0.0:
            return float("inf")
        return output_diff

    def check_fn():
        random_diff = check_once()

        tail_in.zero_()
        gate.zero_()
        history_view[0, 0, 0] = 1.0
        history_view[1, SEQ - 1, 0] = -1.0
        gate_view[0, 1, 0] = 1.0
        gate_view[BLOCK - 2, SEQ - 1, 0] = 1.0
        gate_view[BLOCK - 1, 0, 0] = -1.0
        seam_diff = check_once()

        tail_in.normal_(0.0, 0.25)
        gate.normal_(0.0, 0.25)
        return max(random_diff, seam_diff)

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=TOL)
