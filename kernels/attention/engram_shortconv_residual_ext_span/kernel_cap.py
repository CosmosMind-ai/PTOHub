import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""engram_shortconv_residual_ext_span —— 捕获时代 PTO 候选(修复版)。

挂点(生产 FULL_DECODE_ONLY 捕获区):
  昇腾 V4.1-Flash W4A8 的 engram 短卷积后处理链(decode 表查询后处理段)。
  一次 launch 接管 CANN 三段调用链:
    1) 短卷积(深度可分离, kernel=3, 对 span 窗内三位移做因果加权和)
    2) 残差相加(卷积输出 + 输入隐藏态直通)
    3) cast(fp32 累加域 → bf16 输出, 喂给下游 gate/norm)
  对照 CANN 三段和 ~50us。纯稠密 span, 不碰运行期 gather 索引。

规模门核对:
  - 一次 launch 替换 [conv-span + add(residual) + cast] 三个 CANN 调用;
  - 形状: T=192, H=5120; KW=3;
  - 捕获期纯张量 IO, 无 sync/item/print。

物理约束遵守:
  - 静态形状, 装饰器 runtime_options 强制 NPU;
  - UB 预算: set_vec_tile_shapes(2, 1280) → 2*1280*4B*4buf ≈ 40KB, 安全;
  - 全算术链在 FP32 域内一致(避免 ERR_PARAM_DTYPE_UNSUPPORTED);
  - cast 收尾 fp32 → bf16 (合法)。
"""
import torch
import torch_npu
import pypto

import cap_bench_lib

T, H = 192, 5120
KW = 3
EPS = 1e-6


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def shortconv_residual_cast_span(
        x0: pypto.Tensor((T, H), pypto.DT_BF16),
        x1: pypto.Tensor((T, H), pypto.DT_BF16),
        x2: pypto.Tensor((T, H), pypto.DT_BF16),
        wk: pypto.Tensor((KW, H), pypto.DT_BF16),
        res: pypto.Tensor((T, H), pypto.DT_BF16),
        o: pypto.Tensor((T, H), pypto.DT_BF16)):
    """三段合成: span 短卷积 + residual add + fp32 累加域 cast→bf16。

    y[t] = sum_k wk[k]*x_k[t] + res[t], 输出 cast 到 bf16。
    全链在 FP32 域一致; 权重行先 cast 到 FP32 再广播。
    """
    pypto.set_vec_tile_shapes(2, 1280)

    # 输入统一提升到 FP32 累加域
    a0 = pypto.cast(x0, pypto.DT_FP32)
    a1 = pypto.cast(x1, pypto.DT_FP32)
    a2 = pypto.cast(x2, pypto.DT_FP32)
    r = pypto.cast(res, pypto.DT_FP32)

    # 权重按 tap 取行, 切片后立即 cast 到 FP32, 再 reshape 成 (1,H) 广播形
    w0 = pypto.reshape(pypto.cast(wk[0:1, :], pypto.DT_FP32), (1, H))
    w1 = pypto.reshape(pypto.cast(wk[1:2, :], pypto.DT_FP32), (1, H))
    w2 = pypto.reshape(pypto.cast(wk[2:3, :], pypto.DT_FP32), (1, H))

    # 逐 tap: [T,H] * [1,H] 广播（两侧均 FP32）
    t0 = pypto.mul(a0, w0)
    t1 = pypto.mul(a1, w1)
    t2 = pypto.mul(a2, w2)
    conv = pypto.add(pypto.add(t0, t1), t2)

    y = pypto.add(conv, r)

    o[:] = pypto.cast(y, pypto.DT_BF16)


def _cann_ref(x0, x1, x2, wk, res):
    """CANN 三段复现: span 卷积 → add residual → cast→bf16。"""
    t0 = x0.float() * wk[0:1, :].float()
    t1 = x1.float() * wk[1:2, :].float()
    t2 = x2.float() * wk[2:3, :].float()
    conv = t0 + t1 + t2
    y = conv + res.float()
    return y.to(torch.bfloat16)


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)

    def _rnd(shape, dtype=torch.bfloat16):
        return torch.randn(*shape, dtype=dtype).npu()

    x0 = _rnd((T, H))
    x1 = _rnd((T, H))
    x2 = _rnd((T, H))
    wk = (_rnd((KW, H)).float() * (1.0 / KW)).to(torch.bfloat16)
    res = _rnd((T, H))
    o_pto = torch.zeros(T, H, dtype=torch.bfloat16).npu()
    o_cann = torch.zeros(T, H, dtype=torch.bfloat16).npu()

    def pto_fn():
        shortconv_residual_cast_span(x0, x1, x2, wk, res, o_pto)

    def cann_fn():
        # 三段链一次调用; 输出写到独立 cann buffer, 与 pto 侧 buffer 不混用
        o_cann.copy_(_cann_ref(x0, x1, x2, wk, res))

    def check_fn():
        pto_fn()
        ref = _cann_ref(x0, x1, x2, wk, res)
        torch.npu.synchronize()
        return (o_pto.float() - ref.float()).abs().max().item()

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=0.02)
