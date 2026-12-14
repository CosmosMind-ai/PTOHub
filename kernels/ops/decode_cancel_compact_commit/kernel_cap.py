import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""decode_cancel_compact_commit：静态 192 槽，一次 PTO 调用。

cancel/eos 输入是已通过 generation 校验的 0/1 标记。
状态按原槽输出：0=继续，1=EOS，2=取消；重合时取消优先。
ingress 按原槽顺序稳定压紧，尾部填 ID=0 的 pad 行。下游必须
用 ID=0 屏蔽 KV 写入和结果发布；终止状态不授权提前回收 KV 页。
"""

import torch
import torch_npu
import pypto

import cap_bench_lib


ROWS = 192
WORDS = 32
PAD_KEY = 256


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def compact_commit(
    cancel: pypto.Tensor((1, ROWS), pypto.DT_FP32),
    eos: pypto.Tensor((1, ROWS), pypto.DT_FP32),
    prefix_mask: pypto.Tensor((ROWS, ROWS), pypto.DT_FP32),
    target_rank: pypto.Tensor((ROWS, ROWS), pypto.DT_FP32),
    half_source_id: pypto.Tensor((1, ROWS), pypto.DT_FP32),
    descriptor_table: pypto.Tensor((ROWS + 1, WORDS), pypto.DT_INT32),
    status_out: pypto.Tensor((1, ROWS), pypto.DT_FP32),
    ingress_out: pypto.Tensor((ROWS, WORDS), pypto.DT_INT32),
):
    pypto.set_vec_tile_shapes(16, 192)
    not_cancel = pypto.add(pypto.mul(cancel, -1.0), 1.0)
    retired = pypto.add(cancel, pypto.mul(eos, not_cancel))
    status_out[:] = pypto.add(retired, cancel)
    keep = pypto.add(pypto.mul(retired, -1.0), 1.0)

    inclusive_rank = pypto.reshape(
        pypto.sum(pypto.mul(prefix_mask, keep), -1), (1, ROWS)
    )
    distance = pypto.abs(pypto.sub(target_rank, inclusive_rank))
    shifted = pypto.sub(distance, 1.0)
    twice_match = pypto.sub(pypto.abs(shifted), shifted)
    live_half_id = pypto.mul(half_source_id, keep)
    packed_id = pypto.reshape(
        pypto.sum(pypto.mul(twice_match, live_half_id), -1), (ROWS,)
    )

    pypto.set_vec_tile_shapes(16, 32)
    gather_id = pypto.cast(pypto.cast(packed_id, pypto.DT_FP16), pypto.DT_INT32)
    ingress_out[:] = pypto.index_select(descriptor_table, 0, gather_id)


def build():
    """构建持久设备缓冲和三个零参数闭包。

    前缀矩阵产生每个原槽的 inclusive rank。对整数距离 d，
    abs(d - 1) - (d - 1) 仅在 d=0 时为 2，否则为 0。
    乘以已屏蔽的半槽 ID 后，每个目标行至多有一个非零项。
    槽 ID 0..192 经 FP16 转换仍精确；描述符全程保持 INT32。
    16×192 的 FP32 tile 每个缓冲为 12 KiB。
    """
    torch.npu.set_device(0)
    device = torch.device("npu:0")
    rng = torch.Generator(device="cpu").manual_seed(417)

    source_ids_host = torch.arange(1, ROWS + 1, dtype=torch.int32)
    rank_row = source_ids_host.to(torch.float32).view(1, ROWS)
    rank_col = rank_row.view(ROWS, 1)
    prefix_mask = (rank_row <= rank_col).to(dtype=torch.float32, device=device)
    target_rank = rank_col.expand(ROWS, ROWS).contiguous().to(device)
    half_source_id = (rank_row * 0.5).to(device)

    table_host = torch.randint(
        -(1 << 30), 1 << 30, (ROWS + 1, WORDS),
        generator=rng, dtype=torch.int32,
    )
    table_host[0].zero_()
    table_host[1:, 0].copy_(source_ids_host)
    descriptor_table = table_host.to(device)

    def make_case(count):
        selected = torch.randperm(ROWS, generator=rng)[:count]
        cancel_host = torch.zeros((1, ROWS), dtype=torch.float32)
        eos_host = torch.zeros_like(cancel_host)
        cancel_host[0, selected[::2]] = 1.0
        eos_host[0, selected[1::2]] = 1.0
        eos_host[0, selected[::5]] = 1.0
        return cancel_host, eos_host

    replay_case = make_case(19)
    check_cases = (
        make_case(0),
        make_case(10),
        make_case(38),
        make_case(ROWS),
        replay_case,
    )
    cancel = replay_case[0].to(device)
    eos = replay_case[1].to(device)

    pto_status = torch.empty_like(cancel)
    cann_status = torch.empty_like(cancel)
    pto_ingress = torch.empty((ROWS, WORDS), dtype=torch.int32, device=device)
    cann_ingress = torch.empty_like(pto_ingress)

    source_ids = source_ids_host.to(device)
    pad_keys = torch.full((ROWS,), PAD_KEY, dtype=torch.int32, device=device)
    sorted_keys = torch.empty_like(source_ids)
    sort_order = torch.empty((ROWS,), dtype=torch.int64, device=device)
    cann_gather_id = torch.empty_like(source_ids)

    def pto_fn():
        compact_commit(
            cancel, eos, prefix_mask, target_rank, half_source_id,
            descriptor_table, pto_status, pto_ingress,
        )

    def cann_fn():
        retired = cancel + eos * (1.0 - cancel)
        torch.add(retired, cancel, out=cann_status)
        keys = torch.where(retired.view(ROWS).ne(0), pad_keys, source_ids)
        torch.sort(keys, dim=0, out=(sorted_keys, sort_order))
        torch.bitwise_and(sorted_keys, PAD_KEY - 1, out=cann_gather_id)
        torch.index_select(descriptor_table, 0, cann_gather_id, out=cann_ingress)

    def check_fn():
        maxdiff = 0.0
        try:
            for cancel_host, eos_host in check_cases:
                cancel.copy_(cancel_host)
                eos.copy_(eos_host)
                pto_fn()
                cann_fn()

                cancelled = cancel_host.bool()
                eos_seen = eos_host.bool()
                status_ref = torch.where(
                    cancelled, torch.full_like(cancel_host, 2.0), eos_host
                )
                live_ids = source_ids_host[(~(cancelled | eos_seen)).view(ROWS)]
                padded_ids = torch.zeros(ROWS, dtype=torch.int64)
                padded_ids[:live_ids.numel()] = live_ids
                ingress_ref = table_host.index_select(0, padded_ids).to(torch.int64)

                status_pto = pto_status.cpu()
                status_cann = cann_status.cpu()
                ingress_pto = pto_ingress.cpu().to(torch.int64)
                ingress_cann = cann_ingress.cpu().to(torch.int64)

                for actual, expected in (
                    (status_pto, status_cann),
                    (status_pto, status_ref),
                    (status_cann, status_ref),
                    (ingress_pto, ingress_cann),
                    (ingress_pto, ingress_ref),
                    (ingress_cann, ingress_ref),
                ):
                    difference = (actual - expected).abs().amax().item()
                    if difference != difference:
                        return float("inf")
                    maxdiff = max(maxdiff, float(difference))
        finally:
            cancel.copy_(replay_case[0])
            eos.copy_(replay_case[1])
            torch.npu.synchronize()
        return maxdiff

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=1e-6)
