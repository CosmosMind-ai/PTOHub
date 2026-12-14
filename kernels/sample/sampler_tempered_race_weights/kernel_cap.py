import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""sampler_tempered_race_weights — V4.1-Flash W4A8 / FULL_DECODE_ONLY.

生产挂点：从 vllm-ascend/vllm_ascend/worker/model_runner_v1.py
的 NPUModelRunner logits→sampler 交接，沿实际 dispatch 找到无 top-k/top-p
的 dense 随机采样分支。源码搜索锚点为 vllm/v1/sample/sampler.py 的温度缩放
和 vllm/v1/sample/ops/topk_topp_sampler.py 的随机采样；若镜像由 Ascend
override 接管，以实际执行的 override 为补丁位置，不替换未命中的上游实现。

替换边界：FP32 logits / temperature → 温度除法 → FP32 行 softmax
→ 除以原指数噪声 → 原 argmax。只替换中间三个调用；沿用原 RNG 生成器、
种子、offset、噪声分布、张量布局和 argmax。若 RNG 原排在 softmax 后，
仅在证明其不读 softmax 数据、且前移不改变任何 RNG 的相对次序和消费量时，
才把原 RNG 调用放到融合核之前；否则保留原分支。不要新增 RNG 拷贝。
本版仅接入没有其他消费者需要 scaled logits 或 probabilities 的分支；
两者跨层可见、存在中间 logits 处理、或不满足原位写回语义时，走原路径。

生产准入须先在目标镜像做两项核对：记录实际命中的文件/函数和 sampler
张量 ABI；在 FULL_DECODE_ONLY 的真实 replay trace 中确认三个独立 CANN
设备调用均在同一图内、依赖顺序与上述链一致，并验证融合后是一个设备核，
不是一次 Python 调用下的多个核。若 sampler 位于图外、原链已融合，或
三段之间有不能搬移的消费者，直接淘汰，不跑合成计时。本文件不声称上述
核对已完成，也不把独立捕获通过当作生产挂点命中。

接入方式：图构建时对每个兼容档位调用 bind_pto()，直接绑定现有 logits、
temperature、RNG buffer 和 argmax 输入 buffer；将返回的调用接在原 RNG
写入之后，随后执行原 argmax。图内只调用已绑定的闭包，不重新绑定或分配。

独立验收：T=24/96/192，默认 T=96，可设 PTO_CAPTURE_T。PTO_V_PAD 必须取
生产 sampler 实际归约宽度，而非 LM head storage pitch；默认 129280
表示归约域仅含真实词表。若生产确实按更宽的域归约，则只支持已由上游
写成 -inf、且对应噪声为正有限值的 tail。不在候选内补 pad 或拷贝。
非连续的生产张量不在本版覆盖范围内。

34 µs（8+18+8）是待测预算，不是基线。仅以同 session、同档位、同条件
下 cap_bench_lib 的 replay 设备时间判定；方向晋级另要求实测
(cann_us - pto_us) / cann_us > 0.003，且差值超过测量波动。CAP_BENCH
初筛通过不等于晋级；还需用真实 serving replay 校验 RNG 状态、token
和档位覆盖率。这个组件不加速 prefill，也不随上下文长度增加工作量。
"""

import os
from functools import lru_cache

import cap_bench_lib
import pypto
import torch
import torch_npu

VOCAB_SIZE = 129280
CAPTURE_SIZES = (24, 96, 192)
TOL = 0.02


@lru_cache(maxsize=None)
def _specialize(capture_size, vocab_width):
    if capture_size not in CAPTURE_SIZES or vocab_width < VOCAB_SIZE:
        raise ValueError("unsupported sampler capture shape")

    dense_shape = (capture_size, vocab_width)
    temperature_shape = (capture_size, 1)

    @pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
    def tempered_race(
        logits: pypto.Tensor(dense_shape, pypto.DT_FP32),
        temperature: pypto.Tensor(temperature_shape, pypto.DT_FP32),
        noise: pypto.Tensor(dense_shape, pypto.DT_FP32),
        weights: pypto.Tensor(dense_shape, pypto.DT_FP32),
    ):
        pypto.set_vec_tile_shapes(1, 2048)
        scaled = pypto.div(logits, temperature)
        probabilities = pypto.softmax(scaled, dim=-1)
        weights[:] = pypto.div(probabilities, noise)

    return tempered_race


def bind_pto(logits, temperature, noise, weights):
    """在捕获前绑定四个互不别名的持久张量；由调用方保证生命周期。

    logits 必须已完成原有的 cast 和温度之前的处理。有效行沿用生产
    temperature 的分支与下限约定；本核不做 clamp、NaN 修复或重掩码。
    行 softmax 跨完整词表归约，vec tile 不是 softmax 子域。
    """
    if logits.ndim != 2:
        raise ValueError("sampler logits must be two-dimensional")
    capture_size, vocab_width = logits.shape
    dense_shape = (capture_size, vocab_width)
    operands = (
        (logits, dense_shape),
        (temperature, (capture_size, 1)),
        (noise, dense_shape),
        (weights, dense_shape),
    )
    for tensor, shape in operands:
        if (
            tuple(tensor.shape) != shape
            or tensor.dtype != torch.float32
            or tensor.device.type != "npu"
            or tensor.device != logits.device
            or not tensor.is_contiguous()
        ):
            raise ValueError("unsupported sampler tensor ABI")

    kernel = _specialize(capture_size, vocab_width)

    def pto_fn():
        kernel(logits, temperature, noise, weights)

    return pto_fn


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)
    capture_size = int(os.environ.get("PTO_CAPTURE_T", "96"))
    vocab_width = int(os.environ.get("PTO_V_PAD", str(VOCAB_SIZE)))
    if capture_size not in CAPTURE_SIZES or vocab_width < VOCAB_SIZE:
        raise ValueError("unsupported sampler capture shape")

    dense_shape = (capture_size, vocab_width)
    logits = torch.empty(dense_shape, device="npu", dtype=torch.float32)
    temperature = torch.empty(
        (capture_size, 1), device=logits.device, dtype=torch.float32
    )
    noise = torch.empty_like(logits)
    scaled_ref = torch.empty_like(logits)
    probabilities_ref = torch.empty_like(logits)
    weights_ref = torch.empty_like(logits)
    weights_pto = torch.empty_like(logits)
    pto_fn = bind_pto(logits, temperature, noise, weights_pto)

    def cann_fn():
        torch.div(logits, temperature, out=scaled_ref)
        torch.ops.aten._softmax.out(
            scaled_ref, -1, False, out=probabilities_ref
        )
        torch.div(probabilities_ref, noise, out=weights_ref)

    def prepare_inputs():
        logits.normal_(mean=0.0, std=2.0)
        logits[:, VOCAB_SIZE:] = -torch.inf
        temperature.uniform_(0.25, 2.0)
        noise.exponential_()

    def check_current_inputs():
        pto_fn()
        cann_fn()

        if not torch.equal(
            torch.argmax(weights_pto, dim=-1),
            torch.argmax(weights_ref, dim=-1),
        ):
            return float("inf")

        if not torch.isfinite(weights_pto).all().item():
            return float("inf")
        if not torch.isfinite(weights_ref).all().item():
            return float("inf")
        if vocab_width > VOCAB_SIZE:
            if torch.count_nonzero(weights_pto[:, VOCAB_SIZE:]).item():
                return float("inf")
            if torch.count_nonzero(weights_ref[:, VOCAB_SIZE:]).item():
                return float("inf")

        row_scale = weights_ref.abs().amax(dim=-1)
        if (row_scale <= 0).any().item():
            return float("inf")

        row_error = (weights_pto - weights_ref).abs().amax(dim=-1)
        return (row_error / row_scale).amax().item()

    def check_fn():
        """误差为最差行的相对 L∞；任一 token 不等值即失败。"""
        prepare_inputs()
        random_error = check_current_inputs()

        prepare_inputs()
        logits[0].fill_(-torch.inf)
        logits[0, 0] = 0.0
        logits[0, VOCAB_SIZE - 1] = 0.0
        temperature[0, 0] = 1.0
        noise[0].fill_(1.0)
        tie_error = check_current_inputs()

        prepare_inputs()
        maxdiff = max(random_error, tie_error)
        return maxdiff if maxdiff < TOL else float("inf")

    prepare_inputs()
    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=TOL)
