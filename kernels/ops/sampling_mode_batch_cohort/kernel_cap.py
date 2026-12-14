import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""sampling_mode_batch_cohort：静态 decode 采样尾段基准。

CAP_T=24/96/192；CAP_RANDOM_ROWS 默认取半批。每种形状启动独立进程。

生产接入：沿用基线调度选出的本步请求，不为 cohort 等待或补批。
仅当现有 slot 绑定能直接提供 greedy 在前、random 在后的持久布局，
且 token 能按同一绑定映射回请求时启用；否则回退，不在计时外搬 logits。

随机行消费基线 producer 为对应请求生成的 exponential draw。
保留逐请求 generator 和 draw 次序，不按 cohort 行号生成随机数。
如果重排会改变共享 RNG 的消费次序，或需要 top-k/top-p、logprobs
及此处未实现的采样处理，走原路径。本文件的随机数只用于测试输入。

CANN 对照是全批 greedy、全批随机、按行选结果的 mixed 路径。
若部署版 vLLM 不走这条路径，须用部署版实际 sampler 重新对标。
"""

import os

import cap_bench_lib
import pypto
import torch
import torch_npu


VOCAB = 129280
TOTAL_ROWS = int(os.environ.get("CAP_T", "192"))
if TOTAL_ROWS not in (24, 96, 192):
    raise ValueError("CAP_T must be 24, 96, or 192")

RANDOM_ROWS = int(os.environ.get("CAP_RANDOM_ROWS", str(TOTAL_ROWS // 2)))
if not 3 * TOTAL_ROWS <= 10 * RANDOM_ROWS <= 7 * TOTAL_ROWS:
    raise ValueError("CAP_RANDOM_ROWS must put both cohorts in the 30%–70% range")

GREEDY_ROWS = TOTAL_ROWS - RANDOM_ROWS
TOL = 0.5


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def random_scores_p(
    logits: pypto.Tensor((RANDOM_ROWS, VOCAB), pypto.DT_FP32),
    temperature: pypto.Tensor((RANDOM_ROWS, 1), pypto.DT_FP32),
    exponential: pypto.Tensor((RANDOM_ROWS, VOCAB), pypto.DT_FP32),
    scores: pypto.Tensor((RANDOM_ROWS, VOCAB), pypto.DT_FP32),
):
    pypto.set_vec_tile_shapes(1, 1280)
    scaled = pypto.div(logits, temperature)
    probabilities = pypto.softmax(scaled, -1)
    scores[:] = pypto.div(probabilities, exponential)


def build():
    torch.npu.set_device(0)
    device = torch.device("npu:0")
    fixture_rng = torch.Generator(device="cpu").manual_seed(0)

    logits = torch.randn(
        (TOTAL_ROWS, VOCAB), dtype=torch.float32, generator=fixture_rng
    ).to(device)

    temperature_cpu = torch.ones((TOTAL_ROWS, 1), dtype=torch.float32)
    temperature_cpu[GREEDY_ROWS:].uniform_(0.75, 1.25, generator=fixture_rng)
    temperature = temperature_cpu.to(device)

    exponential = torch.empty((TOTAL_ROWS, VOCAB), dtype=torch.float32)
    exponential.exponential_(1.0, generator=fixture_rng)
    exponential = exponential.to(device)

    is_random = (torch.arange(TOTAL_ROWS) >= GREEDY_ROWS).to(device)
    pto_tokens = torch.full(
        (TOTAL_ROWS,), -1, device=device, dtype=torch.int64
    )
    scores = torch.empty(
        (RANDOM_ROWS, VOCAB), device=device, dtype=torch.float32
    )

    greedy_logits = logits[:GREEDY_ROWS]
    random_logits = logits[GREEDY_ROWS:]
    random_temperature = temperature[GREEDY_ROWS:]
    random_exponential = exponential[GREEDY_ROWS:]
    greedy_tokens = pto_tokens[:GREEDY_ROWS]
    random_tokens = pto_tokens[GREEDY_ROWS:]

    def pto_fn():
        torch.argmax(greedy_logits, dim=-1, out=greedy_tokens)
        random_scores_p(
            random_logits, random_temperature, random_exponential, scores
        )
        torch.argmax(scores, dim=-1, out=random_tokens)
        return pto_tokens

    def cann_fn():
        greedy = torch.argmax(logits, dim=-1)
        scaled = torch.div(logits, temperature)
        probabilities = torch.softmax(scaled, dim=-1)
        probabilities.div_(exponential)
        sampled = torch.argmax(probabilities, dim=-1)
        return torch.where(is_random, sampled, greedy)

    def check_fn():
        pto_tokens.fill_(-1)
        actual = pto_fn()
        expected = cann_fn()
        max_delta = (actual.to(torch.int32) - expected.to(torch.int32)).abs().max()
        torch.npu.synchronize()
        return float(max_delta.item())

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=TOL)
