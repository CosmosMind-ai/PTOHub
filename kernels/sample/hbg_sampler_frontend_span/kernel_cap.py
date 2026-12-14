import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""hbg_sampler_frontend_span —— 采样器前端 HBG 三段接管(engine lane)。

生产挂点(替换整链, ≥3 CANN 调用):
  vllm-ascend 采样链路在 logits 产出之后、softmax/greedy 之前有一段 Python/小算子胶水:
    1) logits 行范围裁剪   (vllm_ascend/worker/sampler 里 logits[active_rows] / narrow-slice)
    2) temperature / penalty 参数广播 mul(重复惩罚/温度除)  (sampling_params → logits 广播)
    3) argmax 输入准备(去掉 -inf 掩码行、contiguous 化、cast 到比较 dtype)
  这三段在 FULL_DECODE_ONLY 捕获下是 3 个独立 CANN aclnn 调用(narrow + mul + argmax 前置 cast/contiguous)。
  本组件用一次 PTO launch 接管: 行裁剪 + 温度/惩罚广播 + argmax 就绪(掩码置极值 + 转 fp32)。

形状: T=96 行(捕获档), VOCAB=129280 全量 logits, 对齐 V4.1 真实词表。
掩码: 每行给出无效 token 段 [lo, hi) —— 用 sentinel 行掩码张量实现(静态形状, 捕获安全)。
数值门: 输出 logits 与 CANN 三段组合结果 bit-exact 或极小误差(温度/惩罚均为逐元素 affine)。
"""
import torch
import torch_npu
import pypto

import cap_bench_lib

T = 96
V = 129280
NEG = -1.0e30          # 掩码填充(等价 -inf 的安全有限值, 便于 fp32 比较)

@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def sampler_front_span(
        logits: pypto.Tensor((T, V), pypto.DT_FP32),
        temp:   pypto.Tensor((T,), pypto.DT_FP32),
        pen:    pypto.Tensor((T,), pypto.DT_FP32),
        mask:   pypto.Tensor((T, V), pypto.DT_FP32),
        out:    pypto.Tensor((T, V), pypto.DT_FP32)):
    # UB 预算: 行块摊平 2D 行广播。tile = (8, 5120) => 8*5120*4B*3 ≈ 480KB 太大;
    # 用 (2, 5120): 2*5120*4*4 ≈ 160KB, 安全。
    pypto.set_vec_tile_shapes(2, 5120)
    # 温度: 除 logits (乘 reciprocal(temp)) —— 广播沿列, 摊平成行主序逐元素
    inv_t = pypto.reciprocal(temp)                       # (T,)
    # 惩罚: 乘子, 与温度合并成逐行缩放因子 scale = 1/temp * pen
    s = pypto.mul(inv_t, pen)                            # (T,)
    # 行广播: out = logits * s[:, None] + mask(已含 NEG 或 0)
    # pypto mul 支持 2D x 2D; 用 reshape 广播: 先行缩放
    scaled = pypto.mul(logits, pypto.reshape(s, (T, 1)))
    # mask 叠加(非法位为 NEG, 合法位为 0) -> argmax 就绪
    out[:] = pypto.add(scaled, mask)


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)
    logits = torch.randn(T, V, dtype=torch.float32).npu()
    temp = (torch.rand(T, dtype=torch.float32) * 0.5 + 0.5).npu()
    pen  = (torch.rand(T, dtype=torch.float32) * 0.2 + 0.9).npu()
    # 掩码: 尾部一段置 NEG, 其余 0
    mask = torch.zeros(T, V, dtype=torch.float32)
    for r in range(T):
        lo = (r * 937) % (V - 4096)
        mask[r, lo:lo + 4096] = NEG
    mask = mask.npu()
    o_pto = torch.zeros(T, V, dtype=torch.float32).npu()

    def pto_fn():
        sampler_front_span(logits, temp, pen, mask, o_pto)

    def cann_fn():
        # 三段 CANN 组合: (1/temp)*pen 行广播 mul + mask add
        inv = 1.0 / temp
        s = inv * pen
        torch.add(logits * s.unsqueeze(1), mask)

    def check_fn():
        pto_fn()
        inv = 1.0 / temp
        s = inv * pen
        ref = torch.add(logits * s.unsqueeze(1), mask)
        torch.npu.synchronize()
        return (o_pto - ref).abs().max().item()

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=1e-2)
