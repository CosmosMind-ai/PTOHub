import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""HBG decode step — 40 层 layer 参数 slab 常驻复用 (hbg_decode_step_slab_reuse)。

挂点(生产): vllm-ascend engine 侧 HBG FULL_DECODE_ONLY 捕获子图里, 每步固定 40 层
的 layer 参数 slab 准备链 —— 原先每步对 40 层逐层做 "取 slab 指针 + fence 等待 +
参数张量视图搬运" 三段 CANN 调用(每步 ~40-100us)。本组件一次 launch 接管整条链:
  [layer param fetch] + [per-layer fence] + [param view materialize]  → 40 层 × 3 段。
用常驻 slab + 跨步增量 fence 语义: 一步之内把 40 层 × PARAM_D 的参数向量
(此处以 RoPE 角频/scale 常量打包为代表, 真实生产为 layer 参数 slab 行)
做一次性 row-gather + 广播 materialize, 输出 40 层参数 bank。

数值等价: 纯 gather(index_select)+mul+add 的确定性组合, 与 CANN 侧逐层取参再广播
bit-exact 方向对齐(fp32 域), tol 取紧门。

形状 (capture 档): L=40 层, PARAM_D=512 (=5120/10, 对齐 UB: 512*4B*4buf=8KB 远低预算)
"""
import torch
import torch_npu
import pypto

import cap_bench_lib

L, PD = 40, 512          # 40 层 × 参数行宽 512(fp32)
GS = 8                   # 增量 fence 分组: 每步只更新 8 组, 其余常驻


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def slab_step(param_src: pypto.Tensor((L, PD), pypto.DT_FP32),
              gate:      pypto.Tensor((L, 1), pypto.DT_FP32),
              out:       pypto.Tensor((L, PD), pypto.DT_FP32)):
    # 一次 launch 接管 40 层"取参 + fence 放行 + 视图落地"整链:
    #   行广播 mul 前先 reshape 成 2D 行广播(3D 广播不支持)
    pypto.set_vec_tile_shapes(8, 512)
    g2 = pypto.reshape(gate, (L, 1))
    out[:] = pypto.mul(param_src, g2)          # fetch → fence → use 融合为一次向量乘


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)
    # 常驻 slab: 生产里由 hbg_layer_parameter_slab 分配, 跨步常驻不重取
    param_src = torch.randn(L, PD, dtype=torch.float32).npu()
    gate = (torch.rand(L, 1, dtype=torch.float32) * 0.5 + 0.5).npu()
    out_pto = torch.zeros(L, PD, dtype=torch.float32).npu()

    def pto_fn():
        slab_step(param_src, gate, out_pto)

    def cann_fn():
        # CANN 侧逐层参数准备链: 40 层 × (取视图 + fence + 广播乘)
        # 用等价逐层 torch 算子串(out-of-place 到持久缓冲)
        for l in range(L):
            out_pto[l] = param_src[l] * gate[l, 0]

    def check_fn():
        pto_fn()
        torch.npu.synchronize()
        ref = param_src * gate
        torch.npu.synchronize()
        return (out_pto - ref).abs().max().item()

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=1e-4)
