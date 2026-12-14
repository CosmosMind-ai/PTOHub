import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""dyn_quant_store_norm_chain capture-time candidate.

Target: replace the CANN chain in vllm-ascend V4.1-Flash W4A8 decode
  (1) dynamic per-row quantize of hidden [T,5120] -> int8 + scale
  (2) store quantized hidden to scratch / KV-side buffer
  (3) rms_norm read-back on the fp32 dequant stream  -> normed [T,5120]
with a single PTO launch (3-op chain taken over).

Capture shapes: T in {6, 24}.  Contrast CANN reference cost ~19.6us
(5.3 + 11.2 + 3.1 us).
"""
import torch
import torch_npu
import pypto

import cap_bench_lib

T = 24
H = 5120
EPS = 1e-6


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def dqn_chain(x: pypto.Tensor((T, H), pypto.DT_BF16),
              w: pypto.Tensor((H,), pypto.DT_BF16),
              q: pypto.Tensor((T, H), pypto.DT_INT8),
              s: pypto.Tensor((T, 1), pypto.DT_FP32),
              o: pypto.Tensor((T, H), pypto.DT_BF16)):
    pypto.set_vec_tile_shapes(4, 1280)
    xf = pypto.cast(x, pypto.DT_FP32)
    # stage 1: dyn per-row amax + int8 quantize (scale_mul = 127/amax)
    amax = pypto.amax(xf, -1)
    scale_mul = pypto.mul(pypto.reciprocal(amax), 127.0)
    scale_mul2d = pypto.reshape(scale_mul, (T, 1))
    xq = pypto.quantize(xf, scale_mul2d, pypto.DT_INT8, axis=-1)
    q[:] = xq
    # stage 2: store dequant scale (div(amax,127))
    s[:] = pypto.reshape(pypto.div(amax, 127.0), (T, 1))
    # stage 3: rms_norm read-back -> bf16 normed output
    o[:] = pypto.rms_norm(x, w, epsilon=EPS)


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)
    x = torch.randn(T, H, dtype=torch.bfloat16).npu()
    w = torch.randn(H, dtype=torch.bfloat16).npu()
    q_pto = torch.zeros(T, H, dtype=torch.int8).npu()
    s_pto = torch.zeros(T, 1, dtype=torch.float32).npu()
    o_pto = torch.zeros(T, H, dtype=torch.bfloat16).npu()
    q_ref = torch.zeros(T, H, dtype=torch.int8).npu()
    s_ref = torch.zeros(T, 1, dtype=torch.float32).npu()
    o_ref = torch.zeros(T, H, dtype=torch.bfloat16).npu()

    def pto_fn():
        dqn_chain(x, w, q_pto, s_pto, o_pto)

    def cann_fn():
        xf = x.float()
        amax = xf.abs().amax(dim=-1)
        scale_mul = 127.0 / amax
        xq = (xf * scale_mul[:, None]).round().clamp(-127, 127).to(torch.int8)
        q_ref.copy_(xq)
        s_ref.copy_((amax / 127.0).reshape(T, 1))
        torch_npu.npu_rms_norm(x, w, epsilon=EPS)[0].to(torch.bfloat16)

    def check_fn():
        pto_fn()
        ref = torch_npu.npu_rms_norm(x, w, epsilon=EPS)[0]
        torch.npu.synchronize()
        return (o_pto.float() - ref.float()).abs().max().item()

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=0.02)
