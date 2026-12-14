import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""sampler_race_ephemeral_prob：FULL_DECODE_ONLY 捕获诊断，不是可晋级组件。

生产入口：vllm-ascend/vllm_ascend/worker/model_runner_v1.py:NPUModelRunner
的 sampler 调用。目标替换点是实际下游 sampler 的无概率输出分支：
FP32 softmax(logits, -1) → 概率除以原指数噪声 → argmax。
上游定位线索为 vllm/v1/sample/ops/topk_topp_sampler.py 的 random_sample；
不能据此认定部署镜像的 Ascend sampler 走该实现，或该调用位于捕获区。

本核只替换 softmax 和 div。score 直写是 div 的输出，不算第三个 CANN
调用；保留的 RNG 和 argmax 也不计入。当前方案不满足规模硬门。
若生产图中找不到该分支，判 production_hook_missing；若找到的仍只有
这两个可替换调用，保留诊断结果，不晋级，也不为基线人为添加 copy_。

每次运行只由 verdict 输出一行：
  python kernel_cap.py --rows 192 --scope score
  python kernel_cap.py --rows 192 --scope race
score 的 cann_us 是同场 B：softmax + div，复用原生指数 RNG 生成的固定噪声。
race 对照两边都包含原生指数 RNG 和 argmax，使用相同 RNG 算子、形状和轴。
这里使用 ATen 的默认 NPU RNG、FP32 dense 路径；部署时须用生产 trace 核对
算子、out 重载下发、生成器映射及流依赖。若生产使用不同实现，不将本结果
视为生产基线。概率/logprob 输出、贪心和投机验证分支不替换。
"""

import argparse
import math

import torch
import torch_npu
import pypto

import cap_bench_lib


VOCAB = 129280
BUCKETS = (6, 24, 96, 192)
TOL = math.nextafter(0.02, 0.0)


def make_score_kernel(rows):
    shape = (rows, VOCAB)

    @pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
    def score_kernel(
        logits: pypto.Tensor(shape, pypto.DT_FP32),
        noise: pypto.Tensor(shape, pypto.DT_FP32),
        score: pypto.Tensor(shape, pypto.DT_FP32),
    ):
        pypto.set_vec_tile_shapes(1, 1280)
        prob = pypto.softmax(logits, -1)
        score[:] = pypto.div(prob, noise)

    return score_kernel


def _score_maxdiff(actual, expected):
    """有限值按行峰值归一化；NaN 和正负 Inf 的位置必须一致。"""
    for predicate in (torch.isnan, torch.isposinf, torch.isneginf):
        if not torch.equal(predicate(actual), predicate(expected)):
            return math.inf

    finite = torch.isfinite(expected)
    actual_finite = torch.where(finite, actual, 0.0)
    expected_finite = torch.where(finite, expected, 0.0)
    row_peak = expected_finite.abs().amax(dim=-1)
    row_error = (actual_finite - expected_finite).abs().amax(dim=-1)
    denom = torch.where(row_peak > 0.0, row_peak, 1.0)
    return (row_error / denom).amax().item()


def build(rows=192, scope="score"):
    if rows not in BUCKETS or scope not in ("score", "race"):
        raise ValueError("unsupported capture bucket or scope")

    torch.npu.set_device(0)
    device = torch.device("npu:0")
    torch.npu.manual_seed(0)
    shape = (rows, VOCAB)
    logits = torch.randn(shape, dtype=torch.float32, device=device)
    fixed_noise = torch.empty_like(logits).exponential_(1.0)
    pto_noise = torch.empty_like(logits)
    cann_noise = torch.empty_like(logits)
    pto_score = torch.empty_like(logits)
    cann_score = torch.empty_like(logits)
    pto_ids = torch.empty((rows,), dtype=torch.int64, device=device)
    cann_ids = torch.empty_like(pto_ids)
    score_kernel = make_score_kernel(rows)

    def cann_score_into(noise):
        torch.ops.aten._softmax.out(logits, -1, False, out=cann_score)
        cann_score.div_(noise)

    def pto_score_only():
        score_kernel(logits, fixed_noise, pto_score)

    def cann_score_only():
        cann_score_into(fixed_noise)

    def pto_race():
        pto_noise.exponential_(1.0)
        score_kernel(logits, pto_noise, pto_score)
        torch.ops.aten.argmax.out(pto_score, -1, False, out=pto_ids)

    def cann_race():
        cann_noise.exponential_(1.0)
        cann_score_into(cann_noise)
        torch.ops.aten.argmax.out(cann_score, -1, False, out=cann_ids)

    def capture_for_check(fn):
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            fn()
        return graph

    def check_fn():
        """计时外做 replay 正确性检查；不在捕获体内读取主机状态。"""
        torch.npu.synchronize()
        saved_rng = torch.npu.get_rng_state(device)
        saved_logits = logits.clone()
        maxdiff = 0.0
        try:
            pto_score_only()
            cann_score_only()
            maxdiff = _score_maxdiff(pto_score, cann_score)

            pto_race()
            cann_race()
            torch.npu.synchronize()
            ref_graph = capture_for_check(cann_race)
            pto_graph = capture_for_check(pto_race)
            ref_state = pto_state = saved_rng

            for step in range(4):
                logits.copy_(saved_logits.roll(step * 257, dims=-1))
                if step == 1:
                    logits[0].zero_()
                elif step == 2:
                    logits[0, 1280:].fill_(-math.inf)
                elif step == 3:
                    logits[0].fill_(-math.inf)
                    logits[0, -1] = 0.0

                torch.npu.synchronize()
                torch.npu.set_rng_state(ref_state, device)
                ref_graph.replay()
                torch.npu.synchronize()
                ref_state = torch.npu.get_rng_state(device)

                torch.npu.set_rng_state(pto_state, device)
                pto_graph.replay()
                torch.npu.synchronize()
                pto_state = torch.npu.get_rng_state(device)

                if not (
                    torch.equal(ref_state, pto_state)
                    and torch.equal(cann_noise, pto_noise)
                    and torch.equal(cann_ids, pto_ids)
                ):
                    return math.inf
                maxdiff = max(maxdiff, _score_maxdiff(pto_score, cann_score))
            return maxdiff
        finally:
            logits.copy_(saved_logits)
            torch.npu.synchronize()
            torch.npu.set_rng_state(saved_rng, device)

    if scope == "race":
        return pto_race, cann_race, check_fn
    return pto_score_only, cann_score_only, check_fn


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, choices=BUCKETS, default=192)
    parser.add_argument("--scope", choices=("score", "race"), default="score")
    args = parser.parse_args()
    pto_fn, cann_fn, check_fn = build(args.rows, args.scope)
    try:
        maxdiff = check_fn()
    except RuntimeError:
        maxdiff = math.inf
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=TOL)
