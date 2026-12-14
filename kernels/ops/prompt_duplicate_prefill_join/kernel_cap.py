import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""prompt_duplicate_prefill_join：首层 pre-attention RMSNorm 设备段近似。

适用条件：模型确实使用此 BF16 RMSNorm，24 个请求同轮冷 miss，
原生路径实际将这 4608 个 token 打包计算。若存在缓存命中、分块调度
或不同的算子融合，应以 prefix cache 开启的原版 serving trace 为准。

合并发生在提交 prefill 之前：对 CPU 上的 token IDs 做哈希筛选和完整
复核，并确认模型版本、adapter、位置、缓存隔离域及所有 forward 输入一致。
本文件从复核成功处开始测量，不以 hidden state 相等作为请求合并条件。

生产中仅提交 leader；原生 KV 块发布后，followers 重新查询前缀缓存，
按原生规则计算剩余 token 并独立采样。失败或取消时重新调度，不共享
未完成的 KV。150 us 筛选线须按实际重复设备工作验证；哈希、复核、分流、
等待及尾部重算对每个请求 TTFT 的影响均不在本设备计时内。
"""

import torch
import torch_npu
import pypto

import cap_bench_lib


REQUESTS = 24
PROMPT = 192
HIDDEN = 5120
EPS = 1e-6


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def leader_norm(
    hidden: pypto.Tensor((PROMPT, HIDDEN), pypto.DT_BF16),
    weight: pypto.Tensor((HIDDEN,), pypto.DT_BF16),
    output: pypto.Tensor((PROMPT, HIDDEN), pypto.DT_BF16),
):
    pypto.set_vec_tile_shapes(4, 1280)
    output[:] = pypto.rms_norm(hidden, weight, epsilon=EPS)


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)

    leader_hidden = torch.randn(PROMPT, HIDDEN, dtype=torch.bfloat16).npu()
    weight = torch.randn(HIDDEN, dtype=torch.bfloat16).npu()
    packed_hidden = leader_hidden.repeat(REQUESTS, 1)
    leader_output = torch.empty_like(leader_hidden)

    def pto_fn():
        leader_norm(leader_hidden, weight, leader_output)

    def cann_fn():
        return torch_npu.npu_rms_norm(packed_hidden, weight, epsilon=EPS)

    def check_fn():
        pto_fn()
        native_output, _ = cann_fn()
        native_rows = native_output.view(REQUESTS, PROMPT, HIDDEN)
        leader_fp32 = leader_output.float()
        per_request_diff = [
            (native_rows[index].float() - leader_fp32).abs().max()
            for index in range(REQUESTS)
        ]
        maxdiff = torch.stack(per_request_diff).max()
        torch.npu.synchronize()
        return maxdiff.item()

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=0.02)
