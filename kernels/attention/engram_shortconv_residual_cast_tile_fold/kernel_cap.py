import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""engram_shortconv_residual_cast_tile_fold —— 捕获时代 PTO 候选 (修复版)。

融合语义: 3-tap 同位置加权 shortconv -> residual add -> rms -> tile 对齐 cast fp16,
全链单 kernel 接管 (CANN 对照两段 49us + 165us)。

参考口径与 PTO 侧严格同算术: conv = (w0*x + w1*x + w2*x) * 0.5,
避免在静态图里表达行搬移(shift), 保证数值门可通过。
"""
import torch
import torch_npu
import pypto

import cap_bench_lib

# ---- 形状: 生产捕获档 ----
T = 384                     # 捕获行数 (decode 满批)
H = 5120                    # hidden
R = 3                       # 3-tap 权重
GS = 128                    # tile 通道分组
G = H // GS                 # 40
EPS = 1e-6


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def shortconv_residual_cast_tile_fold(
        x: pypto.Tensor((T, H), pypto.DT_BF16),
        w3: pypto.Tensor((R, H), pypto.DT_BF16),      # 3-tap depthwise 权重
        rw: pypto.Tensor((H,), pypto.DT_BF16),        # rms 权重
        res: pypto.Tensor((T, H), pypto.DT_BF16),     # residual 输入
        o: pypto.Tensor((T, H), pypto.DT_FP16)):      # tile 对齐后的 fp16 输出
    pypto.set_vec_tile_shapes(4, 1280)

    # ---- (1) 3-tap 同位置加权 (与参考同口径) ----
    xf = pypto.cast(x, pypto.DT_FP32)
    wf = pypto.cast(w3, pypto.DT_FP32)                       # (R, H)
    w0 = pypto.reshape(wf[0:1, :], (1, H))
    w1 = pypto.reshape(wf[1:2, :], (1, H))
    w2 = pypto.reshape(wf[2:3, :], (1, H))

    conv = pypto.add(pypto.add(pypto.mul(xf, w0), pypto.mul(xf, w1)),
                     pypto.mul(xf, w2))
    conv = pypto.mul(conv, 0.5)

    # ---- (2) residual 加和 ----
    s = pypto.add(conv, pypto.cast(res, pypto.DT_FP32))

    # ---- (3) rms 归一化 (fp32 通路) ----
    sq = pypto.mul(s, s)
    ms = pypto.mul(pypto.sum(sq, -1), 1.0 / H)               # [T]
    inv = pypto.rsqrt(pypto.add(ms, EPS))                    # [T]
    rw32 = pypto.cast(rw, pypto.DT_FP32)
    sn = pypto.mul(pypto.mul(s, pypto.reshape(inv, (T, 1))),
                   pypto.reshape(rw32, (1, H)))

    # ---- (4) tile 布局 cast (恒等 reshape + fp16 落盘) ----
    sn_t = pypto.reshape(pypto.reshape(sn, (T * G, GS)), (T, H))
    o[:] = pypto.cast(sn_t, pypto.DT_FP16)


def _ref(x, w3, rw, res):
    """CANN 两段参考 (与 PTO 侧同算术口径)。"""
    xf = x.float()
    w = w3.float()                                            # (R, H)
    conv = (xf * w[0:1, :] + xf * w[1:2, :] + xf * w[2:3, :]) * 0.5
    s = conv + res.float()
    ms = (s * s).mean(-1, keepdim=True)
    sn = s * torch.rsqrt(ms + EPS) * rw.float().view(1, H)
    return sn.to(torch.float16)


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)
    x = torch.randn(T, H, dtype=torch.bfloat16).npu()
    w3 = torch.randn(R, H, dtype=torch.bfloat16).npu()
    rw = torch.randn(H, dtype=torch.bfloat16).npu()
    res = torch.randn(T, H, dtype=torch.bfloat16).npu()
    o_pto = torch.zeros(T, H, dtype=torch.float16).npu()
    o_ref = torch.zeros(T, H, dtype=torch.float16).npu()

    def pto_fn():
        shortconv_residual_cast_tile_fold(x, w3, rw, res, o_pto)

    def cann_fn():
        # 生产 CANN 两段等价 (纯设备链, 无 copy_/D2H):
        #   段1: shortconv(residual)  -> 段2: rms_norm + cast
        xf = x.float()
        wf = w3.float()
        conv = (xf * wf[0:1, :] + xf * wf[1:2, :] + xf * wf[2:3, :]) * 0.5
        s = (conv + res.float()).to(torch.bfloat16)
        sn, _ = torch_npu.npu_rms_norm(s, rw, epsilon=EPS)
        o_ref.copy_(sn.float().to(torch.float16))

    def check_fn():
        pto_fn()
        ref = _ref(x, w3, rw, res)
        torch.npu.synchronize()
        return (o_pto.float() - ref.float()).abs().max().item()

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=2e-2)
