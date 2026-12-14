import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""kernel_cap.py — mla_value_output_bridge, FULL_DECODE_ONLY, T=192。

这是可独立运行的 ABI 验证候选，不是已验证的生产替换。题面未给出实际
split-KV merge 入口、value BMM 的 out ABI 或输出投影入口。本文件用
S=4、value 宽度 128、BF16 矩阵路径作验证；CANN 对照用 ATen/NPU 算子
实现等价 merge，不冒充生产 fused merge，也不把 BF16 MM 当成 W4A8 MM。

生产立项前，先从原 FULL_DECODE_ONLY replay trace 确认两段实际布局
复制的设备时间合计 >= 10 us。再用真实 merge、矩阵入口和张量契约跑
同边界 A/B。尤其要确认原生 BMM 直接写入投影 backing storage：
torch.bmm 接受非连续 out 并不证明没有内部 staging/copy。若 replay
仍有该复制、矩阵核换路或 ABI 不匹配，本候选不能作为双复制消除上线。
本文件的 CAP_BENCH 行仅报告验证路径，不替代上述生产门槛。
"""

import torch
import torch_npu  # 注册 NPU backend
import pypto

import cap_bench_lib


T = 192
HEADS = 64
LATENT = 512
VALUE = 128
HIDDEN = 5120
SPLITS = 4
ROWS = T * HEADS
BLOCK_ROWS = 96
BLOCKS = ROWS // BLOCK_ROWS
EMPTY_LSE = -1.0e30
TOL = 0.02


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def merge_to_value_bmm(
    partial: pypto.Tensor((ROWS, SPLITS * LATENT), pypto.DT_FP32),
    lse: pypto.Tensor((ROWS, SPLITS), pypto.DT_FP32),
    ht_to_th: pypto.Tensor((ROWS,), pypto.DT_INT32),
    bmm_rows: pypto.Tensor((ROWS, LATENT), pypto.DT_BF16),
):
    for block in pypto.loop(
        0, BLOCKS, 1, name="VALUE_BRIDGE_ROWS", idx_name="value_block"
    ):
        start = block * BLOCK_ROWS
        stop = start + BLOCK_ROWS
        row_ids = ht_to_th[start:stop]

        pypto.set_vec_tile_shapes(4, SPLITS)
        weights = pypto.softmax(pypto.index_select(lse, 0, row_ids), -1)

        # 4 * 512 * 4 B * 6 = 48 KiB。每次广播都是二维行广播。
        pypto.set_vec_tile_shapes(4, LATENT)
        values = pypto.index_select(partial, 0, row_ids)
        term0 = pypto.mul(values[:, 0:512], weights[:, 0:1])
        term1 = pypto.mul(values[:, 512:1024], weights[:, 1:2])
        term2 = pypto.mul(values[:, 1024:1536], weights[:, 2:3])
        term3 = pypto.mul(values[:, 1536:2048], weights[:, 3:4])
        merged = pypto.add(pypto.add(term0, term1), pypto.add(term2, term3))
        bmm_rows[start:stop, :] = pypto.cast(merged, pypto.DT_BF16)


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)
    device = torch.device("npu:0")

    # 输入行号 t*HEADS+h；BMM 行号 h*T+t。只预建静态索引，
    # 不预排 partial、不预折叠 split，也不预计算 softmax。
    ht_to_th = (
        torch.arange(ROWS, dtype=torch.int32)
        .view(T, HEADS)
        .transpose(0, 1)
        .contiguous()
        .view(ROWS)
        .to(device)
    )
    partial = torch.randn(
        (ROWS, SPLITS, LATENT), dtype=torch.float32, device=device
    )
    lse = torch.randn((ROWS, SPLITS), dtype=torch.float32, device=device).mul_(3.0)

    # 验证用输入契约：空 split 的 partial 为 0、LSE 为有限哨兵。
    # 全空行 softmax 为均匀分布，乘零 partial 后仍精确输出零。
    partial[0].zero_()
    lse[0].fill_(EMPTY_LSE)
    partial[1, 1:].zero_()
    lse[1, 1:].fill_(EMPTY_LSE)
    partial[2, 3].zero_()
    lse[2, 3].fill_(EMPTY_LSE)
    lse[3, 0] = 30.0
    lse[3, 1:] = -30.0
    partial_rows = partial.view(ROWS, SPLITS * LATENT)

    value_weight = (
        torch.randn((HEADS, LATENT, VALUE), dtype=torch.float32, device=device)
        .mul_(LATENT ** -0.5)
        .to(torch.bfloat16)
    )
    projection_weight = (
        torch.randn((HEADS * VALUE, HIDDEN), dtype=torch.float32, device=device)
        .mul_((HEADS * VALUE) ** -0.5)
        .to(torch.bfloat16)
    )

    pto_bmm_rows = torch.empty((ROWS, LATENT), dtype=torch.bfloat16, device=device)
    pto_bmm_in = pto_bmm_rows.view(HEADS, T, LATENT)
    pto_projection_in = torch.empty(
        (T, HEADS * VALUE), dtype=torch.bfloat16, device=device
    )
    pto_bmm_out = pto_projection_in.view(T, HEADS, VALUE).transpose(0, 1)
    pto_out = torch.empty((T, HIDDEN), dtype=torch.bfloat16, device=device)

    ref_weights = torch.empty_like(lse)
    ref_weights_3d = ref_weights.view(ROWS, SPLITS, 1)
    ref_terms = torch.empty_like(partial)
    ref_merge = torch.empty((ROWS, LATENT), dtype=torch.float32, device=device)
    ref_merge_ht = ref_merge.view(T, HEADS, LATENT).transpose(0, 1)
    ref_bmm_in = torch.empty((HEADS, T, LATENT), dtype=torch.bfloat16, device=device)
    ref_bmm_out = torch.empty((HEADS, T, VALUE), dtype=torch.bfloat16, device=device)
    ref_bmm_out_th = ref_bmm_out.transpose(0, 1)
    ref_projection_in = torch.empty_like(pto_projection_in)
    ref_projection_in_th = ref_projection_in.view(T, HEADS, VALUE)
    ref_out = torch.empty_like(pto_out)

    assert pto_bmm_in.stride() == ref_bmm_in.stride()
    assert pto_bmm_out.stride() == (VALUE, HEADS * VALUE, 1)
    assert pto_bmm_out.data_ptr() == pto_projection_in.data_ptr()

    def pto_fn():
        merge_to_value_bmm(partial_rows, lse, ht_to_th, pto_bmm_rows)
        torch.bmm(pto_bmm_in, value_weight, out=pto_bmm_out)
        torch.mm(pto_projection_in, projection_weight, out=pto_out)

    def cann_fn():
        torch.ops.aten._softmax.out(lse, -1, False, out=ref_weights)
        torch.mul(partial, ref_weights_3d, out=ref_terms)
        torch.sum(ref_terms, dim=1, out=ref_merge)
        ref_bmm_in.copy_(ref_merge_ht)
        torch.bmm(ref_bmm_in, value_weight, out=ref_bmm_out)
        ref_projection_in_th.copy_(ref_bmm_out_th)
        torch.mm(ref_projection_in, projection_weight, out=ref_out)

    def check_fn():
        pto_fn()
        cann_fn()
        merge_diff = (pto_bmm_in.float() - ref_bmm_in.float()).abs().amax()
        bridge_diff = (
            pto_projection_in.float() - ref_projection_in.float()
        ).abs().amax()
        output_diff = (pto_out.float() - ref_out.float()).abs().amax()
        maxdiff = torch.maximum(torch.maximum(merge_diff, bridge_diff), output_diff)
        return torch.where(
            torch.isfinite(maxdiff), maxdiff, torch.full_like(maxdiff, float("inf"))
        ).item()

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=TOL)
