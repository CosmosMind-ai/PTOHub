import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""swiglu 尾段三算子链捕获核 —— swiglu[T,4608->2304] + epilogue 缩放 + 存储。

挂点: 生产 V4.1-Flash W4A8 decode(FULL_DECODE_ONLY 捕获区) MoE 专家 FFN 的
  gate_up_swiglu 尾段, 即 vllm-ascend 模型 forward 中:
    (1) gate_up 输出 [T, 2*2304] 上做 Silu*Mul (swiglu) -> [T, 2304]
    (2) epilogue 逐行缩放 (expert-scale / routed-weight 归一) 
    (3) 写回 down_proj 输入持久张量 (int8 量化走下一跳)
  三段原本是 3 个 CANN 调用 (swiglu 13.6us + mul-scale 3.5us + copy/store 2.8us ≈ 19.9us@T=96),
  本核一次 launch 接管整链, 持续输出为调用方持久张量, 全静态形状可被 NPUGraph 捕获。

算术: 严格按生产 epilogue 语义 —— 逐元素 silu, 门控相乘, 再乘行广播 scale, 落 bf16。
T 取方向指定档: 6 / 24 / 96 三档各一个核, build() 里按 CAP_T 环境变量或默认 96 选。
"""
import os
import torch
import torch_npu
import pypto

import cap_bench_lib

INTER = 2304          # moe_inter (单侧)
T = int(os.environ.get("CAP_T", "96"))   # capture 档: 6/24/96
assert T in (6, 24, 96), f"unsupported capture T={T}"


def _silu(x):
    # silu(x) = x * sigmoid(x); 无 sigmoid 内置 ⇒ 用 exp 组合: x / (1 + exp(-x))
    return pypto.div(x, pypto.add(pypto.full(x.shape, 1.0, pypto.DT_FP32),
                                  pypto.exp(pypto.mul(x, -1.0))))


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def swiglu_epi_store(gate: pypto.Tensor((T, INTER), pypto.DT_BF16),
                     up: pypto.Tensor((T, INTER), pypto.DT_BF16),
                     scale: pypto.Tensor((T, 1), pypto.DT_FP32),
                     out: pypto.Tensor((T, INTER), pypto.DT_BF16)):
    # UB 预算: T 行 × tile 列, 6 buffer fp32; 取 (2, 1152) → 2*1152*4*6 ≈ 55KB, 安全
    pypto.set_vec_tile_shapes(2, 1152)
    g = pypto.cast(gate, pypto.DT_FP32)
    u = pypto.cast(up, pypto.DT_FP32)
    s = _silu(g)
    y = pypto.mul(s, u)                              # swiglu, [T, INTER] fp32
    # 行广播 scale: 3D 广播不支持 ⇒ 摊平成 2D 行广播 [T, INTER] × [T, 1]
    ys = pypto.mul(y, scale)
    out[:] = pypto.cast(ys, pypto.DT_BF16)


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)
    gate = torch.randn(T, INTER, dtype=torch.bfloat16).npu()
    up = torch.randn(T, INTER, dtype=torch.bfloat16).npu()
    scale = (torch.rand(T, 1, dtype=torch.float32) * 0.5 + 0.75).npu()
    o_pto = torch.zeros(T, INTER, dtype=torch.bfloat16).npu()
    o_ref = torch.zeros(T, INTER, dtype=torch.bfloat16).npu()

    def pto_fn():
        swiglu_epi_store(gate, up, scale, o_pto)

    def cann_fn():
        # CANN 对照 = 三段调用链: silu(gate) * up, 再逐行 scale, 最后落 bf16 持久张量
        g = torch.nn.functional.silu(gate.float())
        y = g * up.float()
        z = y * scale
        o_ref.copy_(z.to(torch.bfloat16))            # store 段

    def check_fn():
        pto_fn()
        g = torch.nn.functional.silu(gate.float())
        y = g * up.float()
        z = (y * scale).to(torch.bfloat16)
        torch.npu.synchronize()
        return (o_pto.float() - z.float()).abs().max().item()

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=0.05)
