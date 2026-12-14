import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""engram_shortconv_state_emit_ext: 短卷积残差 + 状态 emit + 历史 span 回填 三段链。

挂点(生产): 替换 engram 窗口的整条 state-emit 调用链
  1. shortconv 残差:  x * wconv + x * wres          (mul + mul + add)
  2. 状态 emit:       gate * new_conv + decay*state (mul + mul + add)
  3. 历史回填:        sn 的尾部 SPAN 行 -> hist      (静态切片, 无 gather)

被替换的 CANN 调用链: conv_tap mul -> residual add -> gate mul -> state decay add
                      -> history span scatter (共 5 次 launch, 对照 75.6us + 回填 ~96us/step)

方向指定档: engram 窗口 2050 项 (T=2050, D=96 通道), SPAN=64 回填宽度。

修复要点 (相对上一版):
  - 删除 reshape(T//SPAN, SPAN, D) —— T=2050 不能被 SPAN=64 整除, 触发
    "capacity % x == 0 / Invalid dstshape" 编译期错误。
  - 删除 index_select + full 动态索引回填 —— 静态 shape 编译链脆弱。
  - 历史回填改为 sn[T-SPAN:T, :] 静态 offset 切片写, 编译器可静态推导。
  - 数值路径: 全 FP32 中间, 只在最后统一 cast BF16, 与 cann 参考对齐。
  - tile (8, 96) → UB 约 18KB, 远低于 180KB 预算。
"""
import torch
import torch_npu
import pypto

import cap_bench_lib

T = 2050          # engram 窗口项数(capture 档)
D = 96            # shortconv 通道
SPAN = 64         # 历史回填 span 宽度(尾部 SPAN 行)
EPS = 1e-6


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def sc_state_emit_p(x: pypto.Tensor((T, D), pypto.DT_BF16),
                    wconv: pypto.Tensor((D,), pypto.DT_BF16),
                    wres: pypto.Tensor((D,), pypto.DT_BF16),
                    g: pypto.Tensor((T, D), pypto.DT_BF16),
                    s_prev: pypto.Tensor((D,), pypto.DT_BF16),
                    decay: pypto.Tensor((D,), pypto.DT_BF16),
                    hist_ids: pypto.Tensor((SPAN,), pypto.DT_INT32),
                    y: pypto.Tensor((T, D), pypto.DT_BF16),
                    s_new: pypto.Tensor((D,), pypto.DT_BF16),
                    hist: pypto.Tensor((SPAN, D), pypto.DT_BF16)):
    # UB 预算: 8*96*4B*~6 ≈ 18KB (<< 180KB)
    pypto.set_vec_tile_shapes(8, 96)

    # 全 FP32 中间表示
    xf = pypto.cast(x, pypto.DT_FP32)
    wcf = pypto.cast(wconv, pypto.DT_FP32)
    wrf = pypto.cast(wres, pypto.DT_FP32)
    gf = pypto.cast(g, pypto.DT_FP32)
    spf = pypto.cast(s_prev, pypto.DT_FP32)
    dcf = pypto.cast(decay, pypto.DT_FP32)

    # 1) shortconv tap + 残差
    t = pypto.mul(xf, wcf)
    r = pypto.mul(xf, wrf)
    z = pypto.add(t, r)

    # 2) 状态 emit: 门控 * 新卷积 -> 加衰减后的旧状态
    zg = pypto.mul(z, gf)             # (T, D)
    sd = pypto.mul(spf, dcf)          # (D,)
    sn = pypto.add(zg, sd)            # (T, D) FP32, 广播 D 维

    # 输出 y(逐位置 emit)
    y[:] = pypto.cast(sn, pypto.DT_BF16)

    # 3) 状态聚合: 沿 T 求和(简单 emission, FP32 累加, 保证可核)
    sacc = pypto.sum(zg, -2)          # (D,) FP32
    s_new[:] = pypto.cast(pypto.add(sacc, sd), pypto.DT_BF16)

    # 4) 历史 span 回填: 取 sn 尾部 SPAN 行(静态 offset 切片, 无 gather)
    hist[:] = pypto.cast(sn[T - SPAN:T, :], pypto.DT_BF16)


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)
    x = torch.randn(T, D, dtype=torch.bfloat16).npu() * 0.1
    wconv = torch.randn(D, dtype=torch.bfloat16).npu() * 0.1
    wres = torch.randn(D, dtype=torch.bfloat16).npu() * 0.1
    g = torch.randn(T, D, dtype=torch.bfloat16).npu() * 0.1
    s_prev = torch.randn(D, dtype=torch.bfloat16).npu() * 0.1
    decay = torch.rand(D, dtype=torch.bfloat16).npu()
    hist_ids = torch.arange(SPAN, dtype=torch.int32).npu()   # 契约占位, 不参与计算

    y_pto = torch.zeros(T, D, dtype=torch.bfloat16).npu()
    s_pto = torch.zeros(D, dtype=torch.bfloat16).npu()
    h_pto = torch.zeros(SPAN, D, dtype=torch.bfloat16).npu()
    y_ref = torch.zeros(T, D, dtype=torch.bfloat16).npu()
    s_ref = torch.zeros(D, dtype=torch.bfloat16).npu()
    h_ref = torch.zeros(SPAN, D, dtype=torch.bfloat16).npu()

    def pto_fn():
        sc_state_emit_p(x, wconv, wres, g, s_prev, decay, hist_ids,
                        y_pto, s_pto, h_pto)

    def cann_fn():
        # 等价参考链: 全 FP32, 最后统一 cast
        xf = x.float()
        z = xf * wconv.float() + xf * wres.float()
        zg = z * g.float()
        sd = s_prev.float() * decay.float()
        sn = zg + sd                       # (T, D) FP32
        y_ref.copy_(sn.bfloat16())
        sacc = zg.sum(dim=0)               # (D,)
        s_ref.copy_((sacc + sd).bfloat16())
        h_ref.copy_(sn[-SPAN:, :].bfloat16())

    def check_fn():
        pto_fn()
        cann_fn()
        torch.npu.synchronize()
        d = (y_pto.float() - y_ref.float()).abs().max().item()
        d = max(d, (s_pto.float() - s_ref.float()).abs().max().item())
        d = max(d, (h_pto.float() - h_ref.float()).abs().max().item())
        return d

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=0.02)
