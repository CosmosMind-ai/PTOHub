import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""kernel_cap.py — sampler_exp_race_stream, FULL_DECODE_ONLY。

生产定位入口：
  vllm-ascend/vllm_ascend/worker/model_runner_v1.py:
  NPUModelRunner.execute_model 的采样边界。

目标替换点：
  沿该边界定位镜像实际绑定的 sampler。检查
  vllm-ascend/vllm_ascend/sample/sampler.py，以及它委托的
  vllm/vllm/v1/sample/sampler.py 和
  vllm/vllm/v1/sample/ops/topk_topp_sampler.py。
  在实际执行的全随机、未过滤分支接管以下设备链：
      温度逐行除法 → 全词表 FP32 softmax → 指数噪声逐元素除法。
  第三个运算直接写入原 argmax 消费的持久 score slab，不增加 copy。

生产接线：
  将 JIT 定义接入实际 sampler 源文件，在建图时选定分支。命中时以
  sampler_exp_race_stream(logits, temperature_col, q, score_slab)
  替换上述三段调用，原 argmax 继续消费 score_slab。q 必须来自原 RNG，
  保持原生成器、调用顺序、shape 和 dtype；只有确认噪声生成不依赖
  softmax 结果、且前移不改变 RNG 顺序时，才可将原 RNG 调用移到融合核前。
  logits 必须已是 FP32，且缩放后的 logits 和除噪前的概率无其他消费者。
  Greedy、混合行、实际发生过滤或中途存在其他变换的分支走原路径。
  不为凑 T 或 V 添补采样行或词表列；T 是 sampler 实际行数，不是模型
  forward 的捕获 token 数。部署宽度不等于 V 时，本特化不挂。

本文件是候选及 bench，不是已安装的 serving patch。没有生产 replay
  trace，不宣称上述调用链已在捕获区执行。晋级前必须有实际调用点改动，
  并确认：原链三段同属生产捕获区；替换后只有一次 PTO 设备 launch；
  同一输入和固定 q 下原 argmax 的 token 逐行完全一致。若采样在图外、
  原链已融合、或 out 版对照的设备链与生产不符，不使用本 benchmark 晋级。
"""

import torch
import torch_npu
import pypto

import cap_bench_lib


T, V = 192, 129280
SCORE_ATOL = 1e-4


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def sampler_exp_race_stream(
    logits: pypto.Tensor((T, V), pypto.DT_FP32),
    temperature_col: pypto.Tensor((T, 1), pypto.DT_FP32),
    exp_noise: pypto.Tensor((T, V), pypto.DT_FP32),
    scores: pypto.Tensor((T, V), pypto.DT_FP32),
):
    pypto.set_vec_tile_shapes(1, 1280)
    scaled = pypto.div(logits, temperature_col)
    probabilities = pypto.softmax(scaled, -1)
    scores[:] = pypto.div(probabilities, exp_noise)


def build():
    """计时只覆盖三算子链；RNG、argmax 和 D2H 均不在计时闭包内。"""
    torch.npu.set_device(0)
    torch.manual_seed(0)
    device = torch.device("npu:0")

    logits = torch.randn((T, V), device=device, dtype=torch.float32)
    temperature_col = torch.linspace(
        0.5, 2.0, T, device=device, dtype=torch.float32
    ).view(T, 1)
    exp_noise = torch.empty_like(logits).exponential_()

    logits[0].fill_(float("-inf"))
    logits[0, 1279:1281].fill_(0.0)
    exp_noise[0, 1279:1281].fill_(1.0)

    logits[1].fill_(float("-inf"))
    logits[1, -1:].fill_(0.0)
    exp_noise[1, -1:].fill_(1.0)

    scaled_ref = torch.empty_like(logits)
    scores_ref = torch.empty_like(logits)
    scores_pto = torch.empty_like(logits)

    def pto_fn():
        sampler_exp_race_stream(logits, temperature_col, exp_noise, scores_pto)

    def cann_fn():
        torch.div(logits, temperature_col, out=scaled_ref)
        torch.softmax(scaled_ref, dim=-1, out=scores_ref)
        scores_ref.div_(exp_noise)

    def check_fn():
        """返回最大绝对分差；任一 token 不同或分差非有限则直接判失败。"""
        scores_pto.fill_(float("nan"))
        pto_fn()
        cann_fn()

        tokens_pto = scores_pto.argmax(dim=-1)
        tokens_ref = scores_ref.argmax(dim=-1)
        if not torch.equal(tokens_pto, tokens_ref):
            return float("inf")

        maxdiff = (scores_pto - scores_ref).abs().amax()
        return maxdiff.item() if torch.isfinite(maxdiff).item() else float("inf")

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=SCORE_ATOL)
