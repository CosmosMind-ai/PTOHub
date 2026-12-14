import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""hbg_layer_parameter_slab_ext_dual_layer —— 双层预取 slab (engine, FULL_DECODE_ONLY 捕获区)。

一次 PTO launch 融合 gather 相邻两层 (L, L+1) 的 norm weight / rotary coeff / w4a8 scale
到 device resident slab 双槽, 覆盖 NPUModelRunner layer 循环入口的 layer 参数 prepare 链。

数值门: gather/pack 无浮点算, 期望 bit-exact (tol 取 0, 用 1e-6 吸收 dtype 边界)。
"""
import torch
import torch_npu
import pypto

import cap_bench_lib

H = 5120
COEF = 64
NG = 40          # H/128 组 scale
L = 40           # 层数
TOL = 1e-6


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def layer_slab_dual(norm_tab: pypto.Tensor((L, H), pypto.DT_BF16),
                    coef_tab: pypto.Tensor((L, COEF), pypto.DT_FP32),
                    scale_tab: pypto.Tensor((L, NG), pypto.DT_FP32),
                    norm_ids: pypto.Tensor((2,), pypto.DT_INT32),
                    norm_out: pypto.Tensor((2, H), pypto.DT_BF16),
                    coef_out: pypto.Tensor((2, COEF), pypto.DT_FP32),
                    scale_out: pypto.Tensor((2, NG), pypto.DT_FP32)):
    # 双槽: 一次 launch 收集相邻两层 (L, L+1) 的 norm/coef/scale 到 device slab 双槽
    pypto.set_vec_tile_shapes(1, 1280)
    norm_out[:] = pypto.index_select(norm_tab, 0, norm_ids)
    pypto.set_vec_tile_shapes(1, 64)
    coef_out[:] = pypto.index_select(coef_tab, 0, norm_ids)
    pypto.set_vec_tile_shapes(1, 40)
    scale_out[:] = pypto.index_select(scale_tab, 0, norm_ids)


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)

    norm_tab = torch.randn(L, H, dtype=torch.bfloat16).npu()
    coef_tab = torch.randn(L, COEF, dtype=torch.float32).npu()
    scale_tab = torch.randn(L, NG, dtype=torch.float32).npu()
    # 双槽选取 (相邻两层, 例如 L=16, 17)
    ids = torch.tensor([16, 17], dtype=torch.int32).npu()

    norm_pto = torch.zeros(2, H, dtype=torch.bfloat16).npu()
    coef_pto = torch.zeros(2, COEF, dtype=torch.float32).npu()
    scale_pto = torch.zeros(2, NG, dtype=torch.float32).npu()

    norm_ref = torch.zeros(2, H, dtype=torch.bfloat16).npu()
    coef_ref = torch.zeros(2, COEF, dtype=torch.float32).npu()
    scale_ref = torch.zeros(2, NG, dtype=torch.float32).npu()

    def pto_fn():
        layer_slab_dual(norm_tab, coef_tab, scale_tab, ids,
                        norm_pto, coef_pto, scale_pto)

    def cann_fn():
        # CANN 对照: 相邻两层逐次 index_select + 写回 slab 双槽 (layer 参数 prepare 链)
        idx = ids.long()
        norm_ref.copy_(torch.index_select(norm_tab, 0, idx))
        coef_ref.copy_(torch.index_select(coef_tab, 0, idx))
        scale_ref.copy_(torch.index_select(scale_tab, 0, idx))

    def check_fn():
        # 先跑 CANN 参考填充 ref, 再跑 PTO, 再比较 (关键修复: 之前 ref 保持 zeros)
        cann_fn()
        pto_fn()
        torch.npu.synchronize()
        d1 = (norm_pto.float() - norm_ref.float()).abs().max().item()
        d2 = (coef_pto - coef_ref).abs().max().item()
        d3 = (scale_pto - scale_ref).abs().max().item()
        return max(d1, d2, d3)

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=TOL)
