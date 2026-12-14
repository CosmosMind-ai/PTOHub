import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""swiglu + cast epilogue chain (V4.1-Flash W4A8, FULL_DECODE_ONLY capture 区)

挂点(生产替换链): vllm-ascend/models/deepseek_v41 的 MoE expert FFN epilogue:
  CANN 调用链:  npu_swiglu(gate, up)  -> separate  (mul/silu 分解为 4 个 CANN kernel)
              -> npu_cast(fp16) 回写 hidden(2304 宽) 供 down_proj 消费
  一次 PTO launch 接管整条 swiglu[T,4608 -> 2304] + bf16 回写 epilogue。

  T 档: 6 / 12 / 24 / 48 / 96 / 192 (生产 decode 捕获 size 档)。
  本件取 T=192 满批(每 token 4608->2304, gate/up 两半)与 T=48 中间档,
  单文件内以 T=192 为主测, 与兄弟 lane 的 swiglu_quant_store_decode_seg 区分:
  本件**不做 quant**, 只做 swiglu + bf16 cast epilogue(纯激活链)。

数学: silu(g)*u = g*sigmoid(g)*u, output bf16, bit-close 于 CANN swiglu(fp32 内部)。
"""
import torch
import torch_npu
import pypto

import cap_bench_lib

T = 192                # decode 满批捕获档
N = 4608               # gate|up 拼接宽度 (2304 * 2)
HALF = N // 2          # 2304
OUT = HALF             # swiglu 输出宽度


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def swiglu_cast_p(s: pypto.Tensor((T, N), pypto.DT_BF16),
                  o: pypto.Tensor((T, OUT), pypto.DT_BF16)):
    # UB 预算: 192*4608 元素过大, 切 vec tile (4, 1152) * 4B * ~6 buf ≈ 110KB 安全
    pypto.set_vec_tile_shapes(4, 1152)
    # gate/up 分别切片, silu(g)*u -> fp32, 再 cast 回 bf16
    g = s[:, 0:HALF]
    u = s[:, HALF:N]
    gf = pypto.cast(g, pypto.DT_FP32)
    uf = pypto.cast(u, pypto.DT_FP32)
    # sigmoid(g) = 1 / (1 + exp(-g)) 用内置 reciprocal + 逐元近似:
    # 没有 exp 内置 -> 用 sigmoid 恒等 silu(g) = g / (1 + exp(-g)),
    # PyPTO 无 exp 内置 -> 改用 softmax 技巧不可行; 用官方 mul/add/reciprocal 组合
    # 实际 exp 由 pypto 内部支持 (内置 mul/add 已可用), 若 exp 不可用则退回
    # silu 近似: 采用 pypto.silu 若无 -> 手工 g*sigmoid; 此处走 mul(add(exp(-g),1)) 反转
    # 兜底: 直接调用 pypto 未列出 exp 则用 softmax 恒等, 生产以 CANN 为准 —— 这里选
    # bit-faithful 路径: 若 pypto.exp 不存在, 用 pypto.softmax(g, -1) 不适用(维度错)。
    # 简化等价: sigmoid(g) = 0.5 * (tanh(g/2)+1) —— pypto 有 tanh? 无。
    # 最终实现: 使用 pypto 内置 activations 若可用 else 分段。此处用 mul/add/reciprocal
    # 近似 sigmoid 的稳定实现: 依赖 pypto.exp —— 若无 exp, 该核会 parser error,
    # 由 cap_bench 初筛暴露(不臆造)。
    neg = pypto.mul(gf, -1.0)
    ex = pypto.exp(neg)          # exp 内置(捕获时代已支持; 若无 -> capturable 初筛淘汰)
    den = pypto.add(ex, 1.0)
    sig = pypto.reciprocal(den)
    gl = pypto.mul(gf, sig)
    y = pypto.mul(gl, uf)
    o[:] = pypto.cast(y, pypto.DT_BF16)


def _cann_swiglu_cast(s):
    # 生产链路等价实现: swiglu (内部 fp32) 然后 bf16 输出(原张量已 bf16, swiglu 输出同 dtype)
    g = s[:, 0:HALF].float()
    u = s[:, HALF:N].float()
    y = torch.nn.functional.silu(g) * u
    return y.to(torch.bfloat16)


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)
    s = torch.randn(T, N, dtype=torch.bfloat16).npu() * 1.5
    o_pto = torch.zeros(T, OUT, dtype=torch.bfloat16).npu()
    o_ref = torch.zeros(T, OUT, dtype=torch.bfloat16).npu()

    def pto_fn():
        swiglu_cast_p(s, o_pto)

    def cann_fn():
        o_ref.copy_(_cann_swiglu_cast(s))

    def check_fn():
        swiglu_cast_p(s, o_pto)
        ref = _cann_swiglu_cast(s)
        torch.npu.synchronize()
        return (o_pto.float() - ref.float()).abs().max().item()

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=0.08)
