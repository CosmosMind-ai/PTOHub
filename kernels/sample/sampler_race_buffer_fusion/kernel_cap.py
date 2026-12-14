import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""sampler_race_buffer_fusion：仅做 FULL_DECODE_ONLY 捕获 bench，未验证生产命中。

生产定位锚点：
  vllm-ascend/vllm_ascend/worker/model_runner_v1.py::NPUModelRunner
  的 logits→sampler 交接。沿部署版本的实际 sampler 分派定位温度缩放，
  再定位无 top-k/top-p 路径的 softmax 和 random_sample 中的 race div_。
  上游对应 vllm/v1/sample/sampler.py 和
  vllm/v1/sample/ops/topk_topp_sampler.py；不假定部署未覆盖这些实现。

替换边界：
  原温度 Div → 原全词表 Softmax(FP32) → 原 race Div(probs, noise)
  替换为 race_p 一次设备 kernel，直接写原 argmax 的输入。
  保留原 exponential RNG、生成器映射、随机数消耗及原 argmax。noise 必须
  在 race_p 前就绪，且不得为此跨越其他 RNG 调用改变生成顺序。
  不消去 softmax、不改用倒数乘法、不在词表 tile 内分别归一化。

仅适用于实际图内的全随机、无概率/对数概率消费者路径。温度必须已经按原
  路径处理，缩放处 logits/温度及 race noise 均须为 FP32。原缩放若就地
  修改 logits，须证明该写回无其他消费者。词表 padding、非活动行及其 ID
  消费按原路径处理；本核不新增 mask，不扩展原 softmax 的有效词表域。
  分支资格随图选择确定，不在 replay 时读取设备值做 Python 分支。

运行：
  SAMPLER_T=24|96|192，SAMPLER_V 填部署 trace 的实际 softmax 轴宽；
  默认 192×129280。可用 SAMPLER_FIXTURE 指向 torch.save 保存的字典，
  键为 logits、temperature、noise，分别来自上述生产边界。无 fixture 时
  仅做编译/捕获 smoke，不作为保留依据。

保留门：
  同 session、同档位、同输入和布局比较。生产 trace 须证明三段均在捕获
  区内且为独立 CANN 调用，bench 的 out 形式须与生产三段的设备实现匹配；
  替换后的 trace 须证明 race_p 只发射一个设备 kernel，且不新增拷贝或
  重排。仅有一个 JIT 调用不算通过。若 sampler 在 graph 外、三段已融合，
  或全轴 softmax 降级为多个 kernel，则判废。
  CAP_BENCH 是初筛；最终仅在生产样本同噪声 ID 全等、有限输出 maxdiff
  < 0.02，且同 session 的三段 replay 设备时间降幅严格 > 0.3% 时保留。
  本文件不修改生产分派，也不把未实测的挂点或耗时标记为已通过。
"""

import os

import torch
import torch_npu
import pypto

import cap_bench_lib


T = int(os.environ.get("SAMPLER_T", "192"))
V = int(os.environ.get("SAMPLER_V", "129280"))
TOL = 0.02

if T not in (24, 96, 192) or V < 2:
    raise ValueError("expected SAMPLER_T in {24, 96, 192} and SAMPLER_V >= 2")


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def race_p(
    logits: pypto.Tensor((T, V), pypto.DT_FP32),
    temperature: pypto.Tensor((T, 1), pypto.DT_FP32),
    noise: pypto.Tensor((T, V), pypto.DT_FP32),
    race_out: pypto.Tensor((T, V), pypto.DT_FP32),
):
    pypto.set_vec_tile_shapes(1, 1280)
    scaled = pypto.div(logits, temperature)
    probs = pypto.softmax(scaled, -1)
    race_out[:] = pypto.div(probs, noise)


def _load_inputs(device):
    fixture_path = os.environ.get("SAMPLER_FIXTURE")
    if not fixture_path:
        torch.manual_seed(0)
        logits = torch.randn((T, V), device=device, dtype=torch.float32)
        temperature = torch.empty((T, 1), device=device, dtype=torch.float32)
        temperature.uniform_(0.25, 2.0)
        noise = torch.empty_like(logits).exponential_(1.0)
        return logits, temperature, noise

    fixture = torch.load(fixture_path, map_location="cpu", weights_only=True)
    inputs = []
    for name, shape in (
        ("logits", (T, V)),
        ("temperature", (T, 1)),
        ("noise", (T, V)),
    ):
        tensor = fixture[name]
        if name == "temperature" and tuple(tensor.shape) == (T,):
            tensor = tensor.unsqueeze(-1)
        if (
            tuple(tensor.shape) != shape
            or tensor.dtype != torch.float32
            or not tensor.is_contiguous()
        ):
            raise ValueError(f"{name}: expected contiguous FP32 {shape}")
        inputs.append(tensor.to(device))
    return tuple(inputs)


def build():
    torch.npu.set_device(0)
    logits, temperature, noise = _load_inputs(torch.device("npu:0"))
    pto_out = torch.empty_like(logits)
    scaled_ref = torch.empty_like(logits)
    cann_out = torch.empty_like(logits)

    def pto_fn():
        race_p(logits, temperature, noise, pto_out)

    def cann_fn():
        torch.div(logits, temperature, out=scaled_ref)
        torch.ops.aten._softmax.out(scaled_ref, -1, False, out=cann_out)
        cann_out.div_(noise)

    def compare_outputs():
        if not torch.isfinite(cann_out).all().item():
            return float("inf"), None
        if not torch.isfinite(pto_out).all().item():
            return float("inf"), None

        ref_ids = cann_out.argmax(dim=-1)
        if not torch.equal(pto_out.argmax(dim=-1), ref_ids):
            return float("inf"), ref_ids

        error = (pto_out - cann_out).abs().amax(dim=-1)
        scale = cann_out.abs().amax(dim=-1)
        safe_scale = torch.where(scale > 0, scale, torch.ones_like(scale))
        relative = error / safe_scale
        relative = relative.masked_fill((scale == 0) & (error != 0), float("inf"))
        return relative.max().item(), ref_ids

    def check_fn():
        """另图只验 replay 正确性；所有计时由 cap_bench_lib 完成。"""
        pto_fn()
        cann_fn()
        torch.npu.synchronize()

        graph = torch.npu.NPUGraph()
        try:
            with torch.npu.graph(graph):
                pto_fn()
                cann_fn()
        except RuntimeError:
            return float("inf")

        graph.replay()
        original_diff, original_ids = compare_outputs()
        if not original_diff < TOL:
            return float("inf")

        try:
            logits.copy_(logits.roll(1, dims=-1))
            noise.copy_(noise.roll(1, dims=-1))
            graph.replay()
            shifted_diff, shifted_ids = compare_outputs()
            if not shifted_diff < TOL or torch.equal(original_ids, shifted_ids):
                return float("inf")
        finally:
            logits.copy_(logits.roll(-1, dims=-1))
            noise.copy_(noise.roll(-1, dims=-1))
            torch.npu.synchronize()

        return max(original_diff, shifted_diff)

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=TOL)
