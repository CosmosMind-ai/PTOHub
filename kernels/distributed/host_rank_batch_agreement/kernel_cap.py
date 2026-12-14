import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""单卡捕获代理：每批一次公共计算，各 rank 槽位保留独立计算。

运行：python kernel_cap.py
可选：CAP_TP=8 python kernel_cap.py
CAP_TP 只改变逻辑槽位数，不初始化分布式通信。
"""

import math
import os

import torch
import torch_npu
import pypto

import cap_bench_lib


REQUESTS = 32
ROWS = REQUESTS * 6
HIDDEN = 5120
EPS = 1e-6
TOL = 0.02


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def common_once(
    common_input: pypto.Tensor((ROWS, HIDDEN), pypto.DT_BF16),
    weight: pypto.Tensor((HIDDEN,), pypto.DT_BF16),
    output: pypto.Tensor((ROWS, HIDDEN), pypto.DT_BF16),
):
    pypto.set_vec_tile_shapes(4, 1280)
    output[:] = pypto.rms_norm(common_input, weight, epsilon=EPS)


def build():
    """构造捕获用闭包和捕获外数值检查闭包。"""
    tp = int(os.environ.get("CAP_TP", "4"))
    if tp not in (4, 8):
        raise ValueError("CAP_TP must be 4 or 8")

    torch.npu.set_device(0)
    torch.manual_seed(0)

    common_input = torch.randn(ROWS, HIDDEN, dtype=torch.bfloat16).npu()
    weight = torch.rand(HIDDEN, dtype=torch.bfloat16).npu()
    local_inputs = tuple(
        torch.randn(ROWS, HIDDEN, dtype=torch.bfloat16).npu()
        for _ in range(tp)
    )
    common_output = torch.zeros_like(common_input)

    def local_compute(local_input):
        return torch_npu.npu_rms_norm(local_input, weight, epsilon=EPS)[0]

    def pto_fn():
        """各槽位共享同一份只读公共输出。"""
        common_once(common_input, weight, common_output)
        return tuple(
            (common_output, local_compute(local_input))
            for local_input in local_inputs
        )

    def cann_fn():
        """各槽位分别重算公共输出，本地计算保持不变。"""
        return tuple(
            (
                torch_npu.npu_rms_norm(common_input, weight, epsilon=EPS)[0],
                local_compute(local_input),
            )
            for local_input in local_inputs
        )

    def check_fn():
        actual = pto_fn()
        expected = cann_fn()
        rank_diffs = []
        for (actual_common, actual_local), (ref_common, ref_local) in zip(
            actual, expected
        ):
            rank_diffs.extend(
                (
                    (actual_common.float() - ref_common.float()).abs().max(),
                    (actual_local.float() - ref_local.float()).abs().max(),
                )
            )

        torch.npu.synchronize()
        maxdiff = torch.stack(rank_diffs).max().item()
        return maxdiff if math.isfinite(maxdiff) else float("inf")

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=TOL)
