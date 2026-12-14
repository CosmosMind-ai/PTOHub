import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""FULL_DECODE_ONLY: 192 行长度，每行固定 16 个连续 SplitKV 分区。

输入为连续 int32[192, 1]，长度范围 [0, 262144]。
width = ceil(length / 16)，第 s 片为
[min(s * width, length), min((s + 1) * width, length))。

MLA 可直接绑定四个连续 int32[192, 16] 输出：
begin、end、valid、empty。empty=1 时该片不读 KV。
本候选不调用 MLA，不访问页表，只测元数据生成。
"""

import torch
import torch_npu
import pypto

import cap_bench_lib


ROWS = 192
SPLITS = 16
MAX_LENGTH = 262144


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def split_bounds_p(
    lengths: pypto.Tensor((ROWS, 1), pypto.DT_INT32),
    split_ids: pypto.Tensor((ROWS, SPLITS), pypto.DT_FP32),
    begin_out: pypto.Tensor((ROWS, SPLITS), pypto.DT_INT32),
    end_out: pypto.Tensor((ROWS, SPLITS), pypto.DT_INT32),
    valid_out: pypto.Tensor((ROWS, SPLITS), pypto.DT_INT32),
    empty_out: pypto.Tensor((ROWS, SPLITS), pypto.DT_INT32),
):
    pypto.set_vec_tile_shapes(8, 16)

    length_fp = pypto.cast(lengths, pypto.DT_FP32)
    width_frac = pypto.mul(pypto.add(length_fp, 7.5), 0.0625)
    width = pypto.sub(pypto.add(width_frac, 8388608.0), 8388608.0)

    raw_begin = pypto.mul(split_ids, width)
    raw_end = pypto.add(raw_begin, width)

    begin_fp = pypto.mul(
        pypto.sub(
            pypto.add(raw_begin, length_fp),
            pypto.abs(pypto.sub(raw_begin, length_fp)),
        ),
        0.5,
    )
    end_fp = pypto.mul(
        pypto.sub(
            pypto.add(raw_end, length_fp),
            pypto.abs(pypto.sub(raw_end, length_fp)),
        ),
        0.5,
    )
    valid_fp = pypto.sub(end_fp, begin_fp)
    valid_minus_one = pypto.sub(valid_fp, 1.0)
    empty_fp = pypto.mul(
        pypto.sub(pypto.abs(valid_minus_one), valid_minus_one),
        0.5,
    )

    begin_out[:] = pypto.cast(begin_fp, pypto.DT_INT32)
    end_out[:] = pypto.cast(end_fp, pypto.DT_INT32)
    valid_out[:] = pypto.cast(valid_fp, pypto.DT_INT32)
    empty_out[:] = pypto.cast(empty_fp, pypto.DT_INT32)


def build():
    """预分配固定地址的输入、输出和 CANN 工作区。

    (length + 7.5) / 16 在输入范围内可由 FP32 精确表示，且不落在
    半整数上。加 2**23 后按 FP32 最近舍入，再减去 2**23，
    得到恰好等于 ceil(length / 16) 的整数。
    后续端点、有效长度和空片标记也都是 FP32 可精确表示的整数。
    """
    torch.npu.set_device(0)
    device = torch.device("npu:0")

    def i32(*shape):
        return torch.empty(shape, device=device, dtype=torch.int32)

    lengths = i32(ROWS, 1)
    split_ids_pto = (
        torch.arange(SPLITS, dtype=torch.float32)
        .repeat(ROWS, 1)
        .to(device)
    )
    pto_outputs = tuple(i32(ROWS, SPLITS) for _ in range(4))
    ref_outputs = tuple(i32(ROWS, SPLITS) for _ in range(4))
    begin_ref, end_ref, valid_ref, empty_ref = ref_outputs

    split_ids_ref = i32(SPLITS)
    split_ids_row_ref = split_ids_ref.view(1, SPLITS)
    width_num_ref = i32(ROWS, 1)
    width_ref = i32(ROWS, 1)
    raw_begin_ref = i32(ROWS, SPLITS)
    raw_end_ref = i32(ROWS, SPLITS)
    empty_bool_ref = torch.empty(
        (ROWS, SPLITS), device=device, dtype=torch.bool
    )

    edge_values = torch.tensor(
        [
            0, 1, 2, 14, 15, 16, 17, 18, 31, 32, 33,
            239, 240, 241, 255, 256, 257, 2047, 2048, 2049,
            65519, 65520, 65521, 65535, 65536, 65537,
            MAX_LENGTH - 17, MAX_LENGTH - 16, MAX_LENGTH - 1, MAX_LENGTH,
        ],
        dtype=torch.int32,
    )
    edge_host = edge_values.repeat(
        (ROWS + edge_values.numel() - 1) // edge_values.numel()
    )[:ROWS].reshape(ROWS, 1)
    generator = torch.Generator().manual_seed(0)
    mixed_host = torch.randint(
        0, MAX_LENGTH + 1, (ROWS, 1), dtype=torch.int32, generator=generator
    )
    mixed_host[::4] = edge_host[::4]
    edge_case = edge_host.to(device)
    mixed_case = mixed_host.to(device)
    lengths.copy_(mixed_case)

    def pto_fn():
        split_bounds_p(lengths, split_ids_pto, *pto_outputs)

    def cann_fn():
        torch.arange(0, SPLITS, 1, out=split_ids_ref)
        torch.add(lengths, SPLITS - 1, out=width_num_ref)
        torch.div(width_num_ref, SPLITS, rounding_mode="floor", out=width_ref)
        torch.mul(width_ref, split_ids_row_ref, out=raw_begin_ref)
        torch.add(raw_begin_ref, width_ref, out=raw_end_ref)
        torch.clamp(raw_begin_ref, max=lengths, out=begin_ref)
        torch.clamp(raw_end_ref, max=lengths, out=end_ref)
        torch.sub(end_ref, begin_ref, out=valid_ref)
        torch.eq(valid_ref, 0, out=empty_bool_ref)
        empty_ref.copy_(empty_bool_ref)

    def check_fn():
        maxdiff = 0.0
        for test_lengths in (edge_case, mixed_case):
            lengths.copy_(test_lengths)
            pto_fn()
            cann_fn()
            diffs = [
                (actual.float() - expected.float()).abs().amax()
                for actual, expected in zip(pto_outputs, ref_outputs)
            ]
            maxdiff = max(maxdiff, torch.stack(diffs).amax().item())
        return maxdiff

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=0.5)
