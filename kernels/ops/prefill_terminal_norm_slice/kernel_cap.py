import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""kernel_cap.py — prefill_terminal_norm_slice，测到 LM head 的输入为止。

目标调用：V4.1-Flash 最后一个 PP stage 的 model.forward 末尾 self.norm(hidden)，
以及 vllm_ascend/worker/model_runner_v1.py 中 compute_logits 前对 hidden 的行选择。
接入时必须同时替换这两处：PTO 直接写连续的 head_input[4, 5120]，原
compute_logits 消费该张量，不再按全序列行号二次索引，也不改 LM head 权重。

启用前用部署镜像的 serving trace 核对实际模块、调用顺序、dtype 和 epsilon：
只接受四条等长、完整、连续排列的 prefill，且各请求只需要最后一行。
若已先选行再 norm、实际为 fused add+rms_norm、还有全行消费者，或 scheduler
排布不符，保留原路径。不能用本脚本构造的 CANN 对照代替生产 trace。

FULL_DECODE_ONLY 本身不捕获 prefill；此处 replay 只测设备成本，不能据此
宣称命中生产 decode 图。S=2048 的 CANN 80 us 是待实测筛选线，不是实测值。
默认测 2048 桶；PREFILL_S=1024 python kernel_cap.py 单独编译、测另一桶。
"""
import os

import torch
import torch_npu
import pypto

import cap_bench_lib


BATCH = 4
HIDDEN = 5120
SEQ = int(os.environ.get("PREFILL_S", "2048"))
if SEQ not in (1024, 2048):
    raise ValueError("PREFILL_S must be 1024 or 2048")

ROWS = BATCH * SEQ
TAIL0 = SEQ - 1
TAIL1 = 2 * SEQ - 1
TAIL2 = 3 * SEQ - 1
TAIL3 = ROWS - 1
EPS = 1e-6


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def terminal_norm_slice(
    hidden: pypto.Tensor((ROWS, HIDDEN), pypto.DT_BF16),
    weight: pypto.Tensor((HIDDEN,), pypto.DT_BF16),
    head_input: pypto.Tensor((BATCH, HIDDEN), pypto.DT_BF16),
):
    pypto.set_vec_tile_shapes(1, 5120)
    head_input[0:1, :] = pypto.rms_norm(
        hidden[TAIL0:SEQ, :], weight, epsilon=EPS
    )
    head_input[1:2, :] = pypto.rms_norm(
        hidden[TAIL1:TAIL1 + 1, :], weight, epsilon=EPS
    )
    head_input[2:3, :] = pypto.rms_norm(
        hidden[TAIL2:TAIL2 + 1, :], weight, epsilon=EPS
    )
    head_input[3:4, :] = pypto.rms_norm(
        hidden[TAIL3:ROWS, :], weight, epsilon=EPS
    )


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)
    device = torch.device("npu:0")
    hidden = torch.randn(ROWS, HIDDEN, dtype=torch.bfloat16, device=device)
    weight = torch.empty(HIDDEN, dtype=torch.bfloat16, device=device)
    weight.uniform_(0.75, 1.25)
    pto_out = torch.full(
        (BATCH, HIDDEN), float("nan"), dtype=torch.bfloat16, device=device
    )
    cann_out = torch.empty_like(pto_out)

    def pto_fn():
        terminal_norm_slice(hidden, weight, pto_out)

    def cann_fn():
        normalized = torch_npu.npu_rms_norm(hidden, weight, epsilon=EPS)[0]
        cann_out.copy_(normalized.view(BATCH, SEQ, HIDDEN)[:, -1, :])

    def check_fn():
        pto_fn()
        cann_fn()
        diff = (pto_out.float() - cann_out.float()).abs().amax()
        torch.npu.synchronize()
        return diff.item()

    return pto_fn, cann_fn, check_fn


def main():
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=0.02)


if __name__ == "__main__":
    main()
