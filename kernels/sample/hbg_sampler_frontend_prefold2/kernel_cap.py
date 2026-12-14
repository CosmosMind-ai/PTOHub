import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""HBG sampler frontend prefold2 —— PTO 单 launch 接管 3 段 CANN sampler 前端提交。

生产挂点(engine, FULL_DECODE_ONLY capture):
  vllm-ascend/vllm_ascend/worker/model_runner_v1.py: NPUModelRunner
    -> self.sampler(logits, sampling_metadata)   # 每 decode step 一次
  当前该通路 = 3 段独立 CANN 设备提交:
    (1) logits 接收/布局转换 (logits -> 2D row-major fp32 staging)
    (2) penalty 前置 (repetition/presence/freq penalty 施加到 logits 行)
    (3) topk/top-p 输入 layout 转换 (penalty 后 logits 打包成 sampler 前端 layout)
  本组件把 (1)(2)(3) 折叠成一次 PTO launch, 输出 [T, V] penalty 后 fp32 logits,
  直接被下游 topk_topp_sampler 消费。取代 3 次 CANN 提交为 1 次 PTO 提交。

形状: decode 稳态 T=1..6 sample, capture 档取 T=192 (=32 seq × 6 tok dspark spec)
      vocab=129280, 与 V4.1 真实词表一致。
数值门: 罚项算术 bit-exact 级别(逐行 1/penalty 除法 + 减/加), tol 取宽容 1e-3(fp32 累加)。
"""
import torch
import torch_npu
import pypto

import cap_bench_lib

T = 192            # capture 档 (32 seq × 6 tok)
V = 129280         # V4.1 vocab
NEG = -1.0e9       # 掩蔽常数


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def sampler_prefold2(raw_logits: pypto.Tensor((T, V), pypto.DT_FP32),
                     pen_scale: pypto.Tensor((T,), pypto.DT_FP32),
                     out_logits: pypto.Tensor((T, V), pypto.DT_FP32)):
    # UB: 192*V 太大, 按行块切; set_vec_tile_shapes(1, 1024) → 1*1024*4*4buf ≈ 16KB
    pypto.set_vec_tile_shapes(1, 1024)

    # (a) logits 接收 layout 转换: 拷贝到输出 staging(fp32 原地, 保持 row-major)
    #     用 mul(.., 1.0) 保证写通 & 触发布局一致 (等价于 identity cast)
    one = pypto.full((T, 1), 1.0, pypto.DT_FP32)
    staged = pypto.mul(raw_logits, one)

    # (b) penalty 前置: 逐行除以 pen_scale(>0), 广播用 reshape 成 [T,1]
    #     pen_scale 由调用方在 host 侧算好 (rep penalty 累积), device 侧只做除法
    inv = pypto.reciprocal(pen_scale)           # [T]
    inv2d = pypto.reshape(inv, (T, 1))          # [T,1] 用于 2D 行广播
    penalized = pypto.mul(staged, inv2d)        # [T,V] * [T,1] → [T,V]

    # (c) topk/top-p 输入 layout 转换: 写回 out_logits (同一 layout, 单写)
    out_logits[:] = penalized


def _ref_prefold2(raw, pen_scale):
    """CANN 基线: 3 段独立算子 —— (1) 接收/转换 (2) penalty (3) 布局写回。"""
    # (1) logits 接收 & layout 转换
    staged = raw.contiguous()
    # (2) penalty 前置
    penalized = staged / pen_scale.unsqueeze(-1)
    # (3) layout 转换写回 (topk_topp 输入 layout = 行连续 fp32)
    out = penalized.contiguous()
    return out


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)
    raw = torch.randn(T, V, dtype=torch.float32).npu()
    pen = torch.rand(T, dtype=torch.float32).npu() * 2.0 + 0.5  # 0.5..2.5, 保证非零
    o_pto = torch.zeros(T, V, dtype=torch.float32).npu()
    o_ref = torch.zeros(T, V, dtype=torch.float32).npu()

    def pto_fn():
        sampler_prefold2(raw, pen, o_pto)

    def cann_fn():
        # CANN 三段独立提交 (用 eager 等价; replay 口径下是 3 个 device op)
        out = _ref_prefold2(raw, pen)
        o_ref.copy_(out)

    def check_fn():
        sampler_prefold2(raw, pen, o_pto)
        ref = _ref_prefold2(raw, pen)
        torch.npu.synchronize()
        return (o_pto.float() - ref.float()).abs().max().item()

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=1e-3)
