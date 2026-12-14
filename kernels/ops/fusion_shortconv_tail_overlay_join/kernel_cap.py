import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""kernel_cap.py — fusion_shortconv_tail_overlay_prefetch_join (decode 捕获区).

生产挂点(替换 CANN 调用链, vllm-ascend deepseek_v41/shortconv.py decode 路径):
  - channel tail epilogue:  y_tail = h * scale_c + bias_c
  - residual overlay:       y      = y_tail + residual
  - prefetch dequant scale: q_scale = 127 / amax(|y|, -1)     (per-token)
一次 launch 接管整链, decode 每 step × 每层执行。

张量契约(持久张量):
  h [T,C] bf16, scale_c [C] bf16, bias_c [C] bf16, resid [T,C] bf16
  y [T,C] bf16 (overlay 输出), q_scale [T] fp32 (下一段 quantize dequant scale)

数值口径: fp32 中间 -> bf16 落盘; per-token amax 沿最后一维(C), 取绝对值,
          q_scale = 127 / amax(|y|)。与 CANN 参考严格同序。
形状档: T=192 (32 seq × 6 tok), C=1024 (shortconv channel)。
"""
import torch
import torch_npu
import pypto

import cap_bench_lib

T, C = 192, 1024


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def shortconv_tail_overlay_prefetch(
        h:       pypto.Tensor((T, C), pypto.DT_BF16),
        scale_c: pypto.Tensor((C,),    pypto.DT_BF16),
        bias_c:  pypto.Tensor((C,),    pypto.DT_BF16),
        resid:   pypto.Tensor((T, C), pypto.DT_BF16),
        y:       pypto.Tensor((T, C), pypto.DT_BF16),
        q_scale: pypto.Tensor((T,),    pypto.DT_FP32)):
    # tile: 32*256*4B*4buf ≈ 131KB <= ~180KB UB 预算
    pypto.set_vec_tile_shapes(32, 256)

    # ---- channel tail + residual overlay (fp32 中间) ----
    h32 = pypto.cast(h,       pypto.DT_FP32)
    s32 = pypto.cast(scale_c, pypto.DT_FP32)
    b32 = pypto.cast(bias_c,  pypto.DT_FP32)
    r32 = pypto.cast(resid,   pypto.DT_FP32)

    t   = pypto.mul(h32, s32)        # [T,C] * [C]  (尾轴广播)
    t   = pypto.add(t,   b32)        # + 逐通道 bias
    y32 = pypto.add(t,   r32)        # + residual

    # ---- bf16 输出 ----
    y[:] = pypto.cast(y32, pypto.DT_BF16)

    # ---- prefetch dequant scale: 127 / amax(|y|, -1) ----
    ay  = pypto.abs(y32)                       # |y| 沿 fp32, 与 CANN 对齐
    am  = pypto.amax(ay, -1)                   # [T] fp32
    inv = pypto.reciprocal(am)                 # [T] fp32
    q_scale[:] = pypto.mul(inv, 127.0)         # 标量在右


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)

    h       = torch.randn(T, C, dtype=torch.bfloat16).npu()
    scale_c = torch.rand(C,    dtype=torch.bfloat16).npu() * 2.0 + 0.5
    bias_c  = torch.randn(C,   dtype=torch.bfloat16).npu() * 0.1
    resid   = torch.randn(T, C, dtype=torch.bfloat16).npu()

    y_pto       = torch.zeros(T, C, dtype=torch.bfloat16).npu()
    q_scale_pto = torch.zeros(T,    dtype=torch.float32).npu()

    def pto_fn():
        shortconv_tail_overlay_prefetch(
            h, scale_c, bias_c, resid, y_pto, q_scale_pto)

    def cann_fn():
        h32 = h.float()
        y32 = h32 * scale_c.float() + bias_c.float() + resid.float()
        y_ref = y32.to(torch.bfloat16)
        am    = y32.abs().amax(dim=-1)        # [T] fp32
        q_ref = 127.0 / am                    # [T] fp32
        _ = (y_ref, q_ref)

    def check_fn():
        pto_fn()
        h32 = h.float()
        y32 = h32 * scale_c.float() + bias_c.float() + resid.float()
        y_ref = y32.to(torch.bfloat16)
        q_ref = (127.0 / y32.abs().amax(dim=-1)).to(torch.float32)
        torch.npu.synchronize()
        dy = (y_pto.float() - y_ref.float()).abs().max().item()
        dq = (q_scale_pto.float() - q_ref).abs().max().item()
        return max(dy, dq)

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=0.02)
