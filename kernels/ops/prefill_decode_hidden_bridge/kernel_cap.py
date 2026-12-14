import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""固定 24 行的 prefill→decode hidden 交接微基准。

计时起点是各末层 FP32 行就绪，终点是首步 BF16 输入就绪。
源槽是预绑的连续存储，不在捕获前拼装生产者已经落盘的输出。
PTO 直接写首步输入；CANN 逐行转换到独立输出后执行 Cat。
"""

import torch
import torch_npu
import pypto

import cap_bench_lib


ROWS = 24
HIDDEN = 5120


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def terminal_store(
    source: pypto.Tensor((ROWS, HIDDEN), pypto.DT_FP32),
    bridge: pypto.Tensor((ROWS, HIDDEN), pypto.DT_BF16),
):
    pypto.set_vec_tile_shapes(4, 1280)
    bridge[:] = pypto.cast(source, pypto.DT_BF16)


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)
    device = torch.device("npu:0")

    source = torch.randn((ROWS, HIDDEN), dtype=torch.float32, device=device)
    pto_input = torch.empty((ROWS, HIDDEN), dtype=torch.bfloat16, device=device)
    cann_input = torch.empty_like(pto_input)

    source_rows = tuple(source.narrow(0, slot, 1) for slot in range(ROWS))
    cann_rows = tuple(
        torch.empty((1, HIDDEN), dtype=torch.bfloat16, device=device)
        for _ in range(ROWS)
    )
    cann_writes = tuple(zip(source_rows, cann_rows))

    def pto_fn():
        terminal_store(source, pto_input)

    def cann_fn():
        for source_row, destination_row in cann_writes:
            destination_row.copy_(source_row)
        torch.cat(cann_rows, dim=0, out=cann_input)

    def check_fn():
        pto_input.fill_(float("inf"))
        cann_input.fill_(float("-inf"))
        pto_fn()
        cann_fn()
        difference = (pto_input.float() - cann_input.float()).abs().amax()
        torch.npu.synchronize()
        return difference.item()

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=1e-8)
