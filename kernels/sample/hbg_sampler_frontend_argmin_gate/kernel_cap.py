import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""PTO 组件修复版: hbg_sampler_frontend_argmin_gate

失败根因: PyPTO MUL 要求两操作数 dtype 一致。上一版把 fp16 logits 与 fp32 归约结果
(reduce / scale) 相乘, 触发 ERR_PARAM_DTYPE_UNSUPPORTED。

修复: 进 kernel 立刻 pypto.cast(logits -> fp32), 全链路 fp32 归约+广播+门控,
输出张量也改为 fp32, check/cann 同口径 fp32。融合语义不变:
  amax(logits) -> 取倒数定标 -> 行广播乘 scale -> 门控输出 (供下游 topk/topp 消费)
"""
import torch
import torch_npu
import pypto

import cap_bench_lib

T = 192                     # decode 满批捕获形状
V = 129280                  # vocab
EPS = 1e-6


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def sampler_frontend_argmin_gate(
        logits: pypto.Tensor((T, V), pypto.DT_FP16),
        scale: pypto.Tensor((T,), pypto.DT_FP32),
        gate_out: pypto.Tensor((T, V), pypto.DT_FP32)):
    # UB: tile 8 x 640, fp32 单块 8*640*4=20KB, 双缓冲 ~40KB, 远低于 180KB 预算。
    pypto.set_vec_tile_shapes(8, 640)

    # 关键修复: 统一升到 fp32, 之后所有 mul/归约 dtype 一致。
    xf = pypto.cast(logits, pypto.DT_FP32)       # (T,V) fp32

    # 行 amax -> (T,) fp32; 取倒数做定标
    rowmax = pypto.amax(xf, -1)                  # (T,) fp32
    inv = pypto.reciprocal(rowmax)               # (T,) fp32
    inv_f = pypto.mul(inv, scale)                # (T,) fp32 * (T,) fp32, 合法

    # 行广播: (T,1) 乘 (T,V), 两侧 fp32
    inv2d = pypto.reshape(inv_f, (T, 1))         # (T,1) fp32
    gated = pypto.mul(xf, inv2d)                 # (T,V) * (T,1) 广播, 全 fp32

    gate_out[:] = gated


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)
    logits = (torch.randn(T, V, dtype=torch.float16) * 2.0).npu()
    scale = torch.rand(T, dtype=torch.float32).npu() + 0.5
    out_pto = torch.zeros(T, V, dtype=torch.float32).npu()
    out_ref = torch.zeros(T, V, dtype=torch.float32).npu()

    def _ref():
        xf = logits.float()                          # (T,V) fp32
        rowmax = torch.amax(xf, dim=-1)              # (T,)
        inv = torch.reciprocal(rowmax) * scale       # (T,)
        return xf * inv.unsqueeze(-1)                # (T,V)

    def pto_fn():
        sampler_frontend_argmin_gate(logits, scale, out_pto)

    def cann_fn():
        out_ref.copy_(_ref())

    def check_fn():
        pto_fn()
        ref = _ref()
        torch.npu.synchronize()
        return (out_pto - ref).abs().max().item()

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=0.05)
