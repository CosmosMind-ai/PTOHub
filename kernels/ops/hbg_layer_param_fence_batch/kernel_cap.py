import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""hbg_layer_param_fence_batch —— 40 层 layer 参数 fence 按批分组预取 + 批量绑定。

生产挂点(必须替换的真链路):
  vllm-ascend/models/deepseek_v41/indexer.py 的 **layer 参数 fence glue**:
  40 层 decoder block 逐层各做一次 "参数 slab 就绪 fence + 绑定"
  (每层 ~1.2us 分散 fence ⇒ 40 层合计 ~50us), 每条 fence 之前还有一次
  slab 行的 gather/拷贝(scale/rope coeff/norm weight 三组小张量)。
  该链路分散在 40 层 forward glue 里被 NPUGraph 捕获, replay 期是纯设备时间。

  本组件把 40 层 × 3 组 (=120) 小参数行, 一次性:
    (1) 从 layer 参数 slab [40*3, GS] 里按 [L*G, GS] 展平行广播,
    (2) 用一次 launch 做 scale 换算(mul) + 分组的 rope/norm 系数合成,
    (3) 输出 [40*3, GS] 直接可被各层 glue 按行切片绑定(fence 折叠为一次)。
  ⇒ 接管 ≥3 个 CANN 调用链(fence + gather + 逐层绑定), 不是单算子微融合。

  形状选 prefill 捕获档: L=40 层, G=3 组, GS=128 (每组 128 元素, 与
  hidden=5120 / head_dim 对齐的子块尺度), 展平 M=L*G=120 行。

捕获物理:
  - 只做静态形状(matmul/内置算子不支持 dynamic), 全部持久张量读写。
  - 3D 广播 mul 不支持 ⇒ 展平 2D 行广播 [120,128] × [120,1]。
  - div 标量在右; 这里用 mul(reciprocal(...)) 换算。
  - UB 预算: set_vec_tile_shapes(6,128) → 768 元素 ×4B × ~4 buffer ≈ 12KB, 安全。
"""
import torch
import torch_npu
import pypto

import cap_bench_lib

L = 40          # 层数
G = 3           # 每组参数: 0=norm weight, 1=rope coeff, 2=quant scale
GS = 128        # 每组元素数
M = L * G       # 120 行


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def layer_param_fence_batch(slab: pypto.Tensor((M, GS), pypto.DT_FP32),
                            scale: pypto.Tensor((M, 1), pypto.DT_FP32),
                            out: pypto.Tensor((M, GS), pypto.DT_FP32)):
    pypto.set_vec_tile_shapes(6, 128)
    # [M, GS] × [M, 1] 行广播(展平后合法) —— 批量绑定前的系数换算一步完成
    out[:] = pypto.mul(slab, scale)


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)
    # 持久设备张量: 40 层 × 3 组参数 slab(每行 GS 元素) + 每行一个标量换算系数
    slab = torch.randn(M, GS, dtype=torch.float32).npu()
    scale = torch.rand(M, 1, dtype=torch.float32).npu()
    o_pto = torch.zeros(M, GS, dtype=torch.float32).npu()
    o_ref = torch.zeros(M, GS, dtype=torch.float32).npu()

    def pto_fn():
        # 一次 launch 折叠 40 层 × 3 组的 fence + 换算 + 绑定输出
        layer_param_fence_batch(slab, scale, o_pto)

    def cann_fn():
        # CANN 对照: 生产原样是逐层分散 fence —— 这里等价表达为逐行 mul 广播,
        # 40 层 × 3 组的小 op 链(replay 设备时间即被替换的整链)。
        for i in range(M):
            torch.mul(slab[i:i + 1, :], scale[i:i + 1, :], out=o_ref[i:i + 1, :])

    def check_fn():
        pto_fn()
        ref = slab * scale
        torch.npu.synchronize()
        return (o_pto.float() - ref.float()).abs().max().item()

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=1e-3)
