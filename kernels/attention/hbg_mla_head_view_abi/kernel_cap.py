import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""kernel_cap.py — hbg_mla_head_view_abi / FULL_DECODE_ONLY.

每进程编译一个静态档：MLA_CAPTURE_T=6、24 或 192，默认 24。
96 不入池：本文件没有官方图 transpose/cast + rotary 入口的 ≥18 us
replay 实测，也没有该物化可删除的证据。

ABI:
  - W4A8 Q 投影保持不变。其连续 BF16 [T,64,512] 输出以零拷贝
    [T*64,512] 视图传给 PTO，行号为 token * 64 + head。
  - 本候选只适用于前 448 列为 non-RoPE、末 64 列为 split-half
    RoPE 的物理布局。若官方投影或 rotary 采用 interleaved，不得直接挂载。
  - non-RoPE 沿用投影原址及其 stride；PTO 只写调用方持有的连续
    BF16 [T*64,64] rotary 输出。下游必须原生接受这两个输入，
    且投影缓冲区须保留到最后一个读取者结束；不得额外 pack。
  - 系数是 rotary 入口已有的 FP32 [T,64]，每行先 cos32 后 sin32。
    若生产入口尚未生成该系数，生成成本必须保留在生产对照窗口内。

standalone 的 CANN 对照是同输入、同输出 ABI 的设备算术参考，不是
官方图替身。不人为添加 transpose/contiguous。verdict 赢只代表该
窗口初筛通过；生产入池还须在同一 FULL_DECODE_ONLY 官方图窗口确认
实际删除了物化，且接上真实消费者后 replay 仍然更快。
"""

import os

import torch
import torch_npu
import pypto

import cap_bench_lib


T = int(os.environ.get("MLA_CAPTURE_T", "24"))
if T not in (6, 24, 192):
    raise ValueError("MLA_CAPTURE_T must be 6, 24, or 192; 96 is not admitted")

HEADS = 64
HEAD_DIM = 512
ROPE_DIM = 64
HALF = ROPE_DIM // 2
ROPE_START = HEAD_DIM - ROPE_DIM
ROPE_MID = ROPE_START + HALF
ROWS = T * HEADS
TOL = 0.03125


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def mla_head_rope_p(
    q_rows: pypto.Tensor((ROWS, HEAD_DIM), pypto.DT_BF16),
    phase: pypto.Tensor((T, ROPE_DIM), pypto.DT_FP32),
    row_token: pypto.Tensor((ROWS,), pypto.DT_INT32),
    rope_out: pypto.Tensor((ROWS, ROPE_DIM), pypto.DT_BF16),
):
    pypto.set_vec_tile_shapes(32, 64)

    phase_rows = pypto.index_select(phase, 0, row_token)
    cos_rows = phase_rows[:, 0:HALF]
    sin_rows = phase_rows[:, HALF:ROPE_DIM]

    q_lo = pypto.cast(q_rows[:, ROPE_START:ROPE_MID], pypto.DT_FP32)
    q_hi = pypto.cast(q_rows[:, ROPE_MID:HEAD_DIM], pypto.DT_FP32)

    rope_lo = pypto.sub(pypto.mul(q_lo, cos_rows), pypto.mul(q_hi, sin_rows))
    rope_hi = pypto.add(pypto.mul(q_hi, cos_rows), pypto.mul(q_lo, sin_rows))

    rope_out[:, 0:HALF] = pypto.cast(rope_lo, pypto.DT_BF16)
    rope_out[:, HALF:ROPE_DIM] = pypto.cast(rope_hi, pypto.DT_BF16)


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)
    device = torch.device("npu:0")

    q_heads = torch.randn(
        (T, HEADS, HEAD_DIM), dtype=torch.bfloat16, device=device
    )
    angles = torch.randn((T, HALF), dtype=torch.float32, device=device)
    phase = torch.cat((angles.cos(), angles.sin()), dim=-1)
    row_token = torch.arange(T, dtype=torch.int32, device=device)
    row_token = row_token.repeat_interleave(HEADS)

    rope_pto = torch.empty(
        (T, HEADS, ROPE_DIM), dtype=torch.bfloat16, device=device
    )
    rope_cann = torch.empty_like(rope_pto)

    q_rows = q_heads.view(ROWS, HEAD_DIM)
    rope_pto_rows = rope_pto.view(ROWS, ROPE_DIM)

    q_lo_view = q_heads[..., ROPE_START:ROPE_MID]
    q_hi_view = q_heads[..., ROPE_MID:HEAD_DIM]
    cos_view = phase[:, None, :HALF]
    sin_view = phase[:, None, HALF:]
    cann_lo_out = rope_cann[..., :HALF]
    cann_hi_out = rope_cann[..., HALF:]

    def pto_fn():
        mla_head_rope_p(q_rows, phase, row_token, rope_pto_rows)

    def cann_fn():
        """FP32 rotary，直接转换写入持久 BF16 输出，不复制 BF16 结果。"""
        q_lo = q_lo_view.float()
        q_hi = q_hi_view.float()
        cann_lo_out.copy_(torch.sub(q_lo * cos_view, q_hi * sin_view))
        cann_hi_out.copy_(torch.add(q_hi * cos_view, q_lo * sin_view))

    def check_fn():
        pto_fn()
        cann_fn()
        diff = (rope_pto.float() - rope_cann.float()).abs()
        return torch.nan_to_num(diff, nan=float("inf")).amax().item()

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=TOL)
