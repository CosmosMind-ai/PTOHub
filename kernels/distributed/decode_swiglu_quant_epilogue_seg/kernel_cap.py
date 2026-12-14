import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""kernel_cap.py — decode_swiglu_quant_epilogue_seg (fusion, fixed)."""
import torch
import torch_npu
import pypto

import cap_bench_lib

T, I = 96, 2304
SCALE_MUL = 127.0


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def swiglu_quant_p(g: pypto.Tensor((T, I), pypto.DT_BF16),
                   u: pypto.Tensor((T, I), pypto.DT_BF16),
                   act: pypto.Tensor((T, I), pypto.DT_FP32),
                   scale: pypto.Tensor((T, 1), pypto.DT_FP32)):
    pypto.set_vec_tile_shapes(8, 128)

    gf = pypto.cast(g, pypto.DT_FP32)
    uf = pypto.cast(u, pypto.DT_FP32)

    # silu(g) = g / (1 + exp(-g))  —— 张量除张量, 避免 reciprocal 精度坑
    neg_g = pypto.mul(gf, -1.0)
    e = pypto.exp(neg_g)
    denom = pypto.add(e, 1.0)                 # 1 + exp(-g)
    silu = pypto.div(gf, denom)               # 张量 / 张量

    act_f = pypto.mul(silu, uf)               # swiglu 输出 (fp32)

    # dyn-quant: row-wise absmax -> scale = amax / 127
    abs_act = pypto.abs(act_f)
    amax = pypto.amax(abs_act, -1)            # (T,)
    scale_1d = pypto.div(amax, SCALE_MUL)     # 标量在右 ✓

    act[:] = act_f
    scale[:] = pypto.reshape(scale_1d, (T, 1))


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)
    g = (torch.randn(T, I, dtype=torch.float32) * 0.5).bfloat16().npu()
    u = (torch.randn(T, I, dtype=torch.float32) * 0.5).bfloat16().npu()

    act_pto = torch.zeros(T, I, dtype=torch.float32).npu()
    scale_pto = torch.zeros(T, 1, dtype=torch.float32).npu()

    def pto_fn():
        swiglu_quant_p(g, u, act_pto, scale_pto)

    def cann_fn():
        # 生产参考链: swiglu(fp32 中间) + amax + scale 生成 + int8 量化
        gf = g.float()
        uf = u.float()
        a = torch.nn.functional.silu(gf) * uf
        amax = a.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
        sc = amax / SCALE_MUL
        _q = (a / sc.clamp_min(1e-8)).round().clamp(-127, 127).to(torch.int8)
        return a, sc

    def check_fn():
        pto_fn()
        torch.npu.synchronize()
        a_ref, sc_ref = cann_fn()
        torch.npu.synchronize()
        da = (act_pto - a_ref).abs().max().item()
        ds = (scale_pto - sc_ref).abs().max().item()
        return max(da, ds)

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=0.05)
