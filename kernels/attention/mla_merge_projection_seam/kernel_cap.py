import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""mla_merge_projection_seam：FULL_DECODE_ONLY，T=24 验证桶。

共同输入 ABI：
  partial[head*T + token, split*D + channel]：FP32、各 split 已归一化的值。
  lse[head*T + token, split]：FP32、各 split 的 logsumexp。
  空 split 的 LSE 为 -inf，payload 必须有限。若生产 padding 行全空，
  此 ABI 要求 producer 已输出一个 LSE=0、payload=0 的中性 split；
  benchmark 不在计时区外重排或归并生产输入。

共同输出 ABI：
  BF16 ND [T, H*D]，列索引为 head*D + channel。
  PTO 将 fold 的末次写回直接定址到此缓冲，不生成 head-major 输出。
  CANN 对照为 softmax + BMM + head-major 到 token-major 的布局拷贝，
  不是对未提供的生产 fused merge API 的性能声明。

verdict 只计 seam 的 NPUGraph replay 设备时间。数值验收让两路输出
直接进入同一 GEMM，使用同一份验证权重；GEMM 不计入 seam 的 35 us
筛选线。该 GEMM 验证布局交接，不把验证权重当作生产 W4A8 权重。
"""

import math

import torch
import torch_npu
import pypto

import cap_bench_lib


T, H, S, D = 24, 64, 8, 512
ROWS = H * T
PARTIAL_WIDTH = S * D
PROJ_WIDTH = H * D
HIDDEN = 5120
TOL = 0.02


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def fold_to_projection(
    partial: pypto.Tensor((ROWS, PARTIAL_WIDTH), pypto.DT_FP32),
    lse: pypto.Tensor((ROWS, S), pypto.DT_FP32),
    proj_in: pypto.Tensor((T, PROJ_WIDTH), pypto.DT_BF16),
):
    for head_idx in pypto.loop(0, H, 1, name="fold_heads", idx_name="head_idx"):
        row_start = head_idx * T
        col_start = head_idx * D

        pypto.set_vec_tile_shapes(4, 8)
        weights = pypto.softmax(lse[row_start:row_start + T, :], -1)

        pypto.set_vec_tile_shapes(4, 512)
        values = partial[row_start:row_start + T, :]
        accum = pypto.mul(values[:, 0:512], weights[:, 0:1])
        accum = pypto.add(accum, pypto.mul(values[:, 512:1024], weights[:, 1:2]))
        accum = pypto.add(accum, pypto.mul(values[:, 1024:1536], weights[:, 2:3]))
        accum = pypto.add(accum, pypto.mul(values[:, 1536:2048], weights[:, 3:4]))
        accum = pypto.add(accum, pypto.mul(values[:, 2048:2560], weights[:, 4:5]))
        accum = pypto.add(accum, pypto.mul(values[:, 2560:3072], weights[:, 5:6]))
        accum = pypto.add(accum, pypto.mul(values[:, 3072:3584], weights[:, 6:7]))
        accum = pypto.add(accum, pypto.mul(values[:, 3584:4096], weights[:, 7:8]))

        proj_in[:, col_start:col_start + D] = pypto.cast(accum, pypto.DT_BF16)


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)
    device = torch.device("npu:0")

    partial = torch.empty((ROWS, PARTIAL_WIDTH), device=device, dtype=torch.float32)
    partial.normal_(std=0.5)
    lse = torch.empty((ROWS, S), device=device, dtype=torch.float32)
    lse.normal_(mean=80.0, std=8.0)
    lse[1::3, 6:].fill_(float("-inf"))

    pto_in = torch.empty((T, PROJ_WIDTH), device=device, dtype=torch.bfloat16)
    cann_in = torch.empty_like(pto_in)
    partial_bmm = partial.view(ROWS, S, D)
    prob = torch.empty((ROWS, S), device=device, dtype=torch.float32)
    prob_bmm = prob.view(ROWS, 1, S)
    merged = torch.empty((ROWS, 1, D), device=device, dtype=torch.float32)
    merged_thd = merged.view(H, T, D).transpose(0, 1)
    cann_thd = cann_in.view(T, H, D)

    proj_weight = torch.empty(
        (PROJ_WIDTH, HIDDEN), device=device, dtype=torch.bfloat16
    )
    proj_weight.normal_(std=PROJ_WIDTH ** -0.5)
    pto_projected = torch.empty((T, HIDDEN), device=device, dtype=torch.bfloat16)
    cann_projected = torch.empty_like(pto_projected)

    def pto_fn():
        fold_to_projection(partial, lse, pto_in)

    def cann_fn():
        torch.ops.aten._softmax.out(lse, -1, False, out=prob)
        torch.bmm(prob_bmm, partial_bmm, out=merged)
        cann_thd.copy_(merged_thd)

    def project(proj_in, projected):
        torch.mm(proj_in, proj_weight, out=projected)

    def check_current_inputs():
        pto_in.fill_(float("nan"))
        cann_in.fill_(float("nan"))
        pto_fn()
        cann_fn()
        project(pto_in, pto_projected)
        project(cann_in, cann_projected)

        seam_diff = (pto_in.float() - cann_in.float()).abs().amax()
        proj_diff = (pto_projected.float() - cann_projected.float()).abs().amax()
        diff = torch.maximum(seam_diff, proj_diff).item()
        return diff if math.isfinite(diff) else float("inf")

    def check_fn():
        normal_diff = check_current_inputs()
        saved_lse = lse[:2].clone()
        saved_neutral_payload = partial[0, :D].clone()

        lse[:2].fill_(float("-inf"))
        lse[0, 0] = 0.0
        lse[1, S - 1] = -900.0
        partial[0, :D].zero_()

        try:
            edge_diff = check_current_inputs()
        finally:
            lse[:2].copy_(saved_lse)
            partial[0, :D].copy_(saved_neutral_payload)

        return max(normal_diff, edge_diff)

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=TOL)
