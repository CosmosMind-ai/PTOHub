import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""splitkv_producer_abi：T=24、H=64、S=16 的捕获区 ABI 验证。

两条路径在图内执行相同的稠密 split attention producer。PTO 直接读取
producer 的 split-major 输出；CANN 算子对照先物化为 row-major，再 merge。
两边均使用调用方持有的设备缓冲区，计时包含 producer、交界和 merge。

这是可独立运行的 ABI 微基准，不是 V4.1 生产回放：题目未提供原 CANN
paged split producer/merge 的调用入口、输出描述符和空 split 约定。
本文件使用 CANN 基础算子构造对照；不能用所得结果判定生产 60 us 筛选线。
生产接入时必须保留真实页表行走、split 调度和掩码计算在捕获区内，并核实原
Contiguous 确实物化了这里比较的轴序。
"""
import math

import torch
import torch_npu
import pypto

import cap_bench_lib


TOKENS = 24
HEADS = 64
SPLITS = 16
VALUE_DIM = 512
QK_DIM = VALUE_DIM + 64
ROWS = TOKENS * HEADS
SPLIT_ROWS = SPLITS * ROWS
FOLD_WIDTH = ROWS * VALUE_DIM

KEYS_PER_SPLIT = 16
KEYS = SPLITS * KEYS_PER_SPLIT
SCORE_SCALE = QK_DIM ** -0.5
EMPTY_LOGIT = -1.0e30
TOL = 0.02


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def merge_split_major(
    partial: pypto.Tensor((SPLITS, ROWS, VALUE_DIM), pypto.DT_BF16),
    lse: pypto.Tensor((SPLITS, ROWS), pypto.DT_FP32),
    out: pypto.Tensor((ROWS, VALUE_DIM), pypto.DT_BF16),
):
    """两张连续表共用 row=t*64+h；split/row 轴序一致。

    partial 元素 stride=(786432, 512, 1)，LSE stride=(1536, 1)。
    空 split 写 partial=0、LSE=-1e30；全空行因此得到零输出，
    不会对一列全 -inf 做 softmax。有效 LSE 必须有限且远离该哨兵。
    """
    pypto.set_vec_tile_shapes(16, 256)
    weights = pypto.softmax(lse, 0)

    pypto.set_vec_tile_shapes(8, 512)
    partial_rows = pypto.reshape(partial, [SPLIT_ROWS, VALUE_DIM])
    weight_rows = pypto.reshape(weights, [SPLIT_ROWS, 1])
    weighted_rows = pypto.mul(
        pypto.cast(partial_rows, pypto.DT_FP32), weight_rows
    )

    pypto.set_vec_tile_shapes(16, 256)
    split_vectors = pypto.reshape(weighted_rows, [SPLITS, FOLD_WIDTH])
    merged = pypto.sum(split_vectors, 0)
    out[:] = pypto.cast(
        pypto.reshape(merged, [ROWS, VALUE_DIM]), pypto.DT_BF16
    )


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)
    device = torch.device("npu:0")

    def empty(shape, dtype):
        return torch.empty(shape, dtype=dtype, device=device)

    query = torch.randn(
        (TOKENS, HEADS, QK_DIM), dtype=torch.bfloat16, device=device
    )
    key = torch.randn(
        (TOKENS, KEYS, QK_DIM), dtype=torch.bfloat16, device=device
    )
    value = torch.randn(
        (SPLITS * TOKENS, KEYS_PER_SPLIT, VALUE_DIM),
        dtype=torch.bfloat16,
        device=device,
    )
    key_transposed = key.transpose(1, 2)
    lanes = torch.arange(KEYS_PER_SPLIT, dtype=torch.int32, device=device)

    timed_lengths = torch.full(
        (SPLITS, TOKENS), KEYS_PER_SPLIT, dtype=torch.int32, device=device
    )
    lengths = empty((SPLITS, TOKENS), torch.int32)
    lengths.copy_(timed_lengths)

    def make_producer():
        """为一个回放路径绑定独占、地址稳定的 producer 缓冲区。"""
        partial = empty((SPLITS, ROWS, VALUE_DIM), torch.bfloat16)
        lse = empty((SPLITS, ROWS), torch.float32)
        qk = empty((TOKENS, HEADS, KEYS), torch.bfloat16)
        score_shape = (SPLITS, TOKENS, HEADS, KEYS_PER_SPLIT)
        scores = empty(score_shape, torch.float32)
        probabilities = empty(score_shape, torch.float32)
        invalid = empty((SPLITS, TOKENS, KEYS_PER_SPLIT), torch.bool)
        probabilities_bf16 = empty(score_shape, torch.bfloat16)

        qk_split_view = qk.view(
            TOKENS, HEADS, SPLITS, KEYS_PER_SPLIT
        ).permute(2, 0, 1, 3)
        invalid_view = invalid.unsqueeze(2)
        lengths_view = lengths.unsqueeze(-1)
        lse_view = lse.view(SPLITS, TOKENS, HEADS)
        probability_batches = probabilities_bf16.view(
            SPLITS * TOKENS, HEADS, KEYS_PER_SPLIT
        )
        partial_batches = partial.view(SPLITS * TOKENS, HEADS, VALUE_DIM)

        def produce():
            torch.bmm(query, key_transposed, out=qk)
            scores.copy_(qk_split_view)
            scores.mul_(SCORE_SCALE)
            torch.ge(lanes, lengths_view, out=invalid)
            scores.masked_fill_(invalid_view, EMPTY_LOGIT)
            torch.logsumexp(scores, dim=-1, out=lse_view)
            torch.ops.aten._softmax.out(scores, -1, False, out=probabilities)
            probabilities.masked_fill_(invalid_view, 0.0)
            probabilities_bf16.copy_(probabilities)
            torch.bmm(probability_batches, value, out=partial_batches)

        return produce, partial, lse

    pto_produce, pto_partial, pto_lse = make_producer()
    cann_produce, cann_partial, cann_lse = make_producer()
    pto_out = empty((ROWS, VALUE_DIM), torch.bfloat16)
    cann_out = empty((ROWS, VALUE_DIM), torch.bfloat16)
    cann_acc = empty((ROWS, VALUE_DIM), torch.float32)
    cann_partial_view = cann_partial.transpose(0, 1)
    cann_lse_view = cann_lse.transpose(0, 1)

    def pto_fn():
        pto_produce()
        merge_split_major(pto_partial, pto_lse, pto_out)

    def cann_fn():
        cann_produce()
        partial_row_major = cann_partial_view.contiguous()
        lse_row_major = cann_lse_view.contiguous()
        weights = torch.softmax(lse_row_major, dim=-1)
        weighted = partial_row_major.float() * weights.unsqueeze(-1)
        torch.sum(weighted, dim=1, out=cann_acc)
        cann_out.copy_(cann_acc)

    def check_fn():
        """只在捕获外读回；复用同一设备地址检查 split 变空后的覆盖。"""
        mixed_lengths = torch.randint(
            0, KEYS_PER_SPLIT + 1, (SPLITS, TOKENS), dtype=torch.int32
        )
        mixed_lengths[:, 0] = 0
        mixed_lengths[:, 1] = 0
        mixed_lengths[-1, 1] = 1
        mixed_lengths = mixed_lengths.to(device)
        maxdiff = 0.0

        try:
            for case_lengths in (timed_lengths, mixed_lengths):
                lengths.copy_(case_lengths)
                pto_fn()
                cann_fn()
                diff = (pto_out.float() - cann_out.float()).abs().amax().item()
                if not math.isfinite(diff):
                    return math.inf
                maxdiff = max(maxdiff, diff)

            if pto_out[:HEADS].abs().amax().item() != 0.0:
                return math.inf
            return maxdiff
        finally:
            lengths.copy_(timed_lengths)

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=TOL)
