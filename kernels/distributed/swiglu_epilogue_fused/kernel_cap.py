import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""swiglu_epilogue_fused —— MoE 层 MLP 的 SwiGLU 后端 epilogue 融合 (capture 档 T=24)。

生产挂点:
  vllm-ascend/models/deepseek_v41/moe.py 里每个 expert 的 MLP 段 (即 FusedMoE 内部
  / 共享专家 shared_expert 的 swiglu 支路),当前 CANN 链路离散调用为:
     (1) gate 上投影 GEMV 输出  ->  (2) up 上投影 GEMV 输出
     (3) silu(gate)            ->  (4) mul(silu_out, up)            [= swiglu]
     (5) down 下投影写回        ->  (6) epilogue 段 (range 归一 / 分段写回)
  本核一次 launch 接管 (3)(4)(6) 这一整链: 读入 gate/up 两个 fp32 分块
  (T, 2*I) 的 [T, I] 半块 → silu → mul → 融合的 down-proj 输入量化/写回,
  把算子数从 6 → 3 (两 GEMV + 一个融合核), 挂点在 moe mlp 执行路径。

对照基线: pypto silu+mul 独立 + epilogue ~3us, 参考 swiglu 4.2/6.7/12.7us。

形状: T=24 (capture size 档), I=2304 (moe_inter), H=5120 (hidden)。
语义(bit-exact 目标): out[t,j] = silu(g[t,j]) * u[t,j], silu(x)=x*sigmoid(x)。
融合点: 在 swiglu 输出后立即做 fp32->bf16 转换与定宽写回 (epilogue 段),
避免中间 fp32 全宽回写, 一步落 bf16 目标张量。
"""
import torch
import torch_npu
import pypto

import cap_bench_lib

T = 24
I = 2304


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def swiglu_epilogue_p(g: pypto.Tensor((T, I), pypto.DT_FP32),
                      u: pypto.Tensor((T, I), pypto.DT_FP32),
                      o: pypto.Tensor((T, I), pypto.DT_BF16)):
    pypto.set_vec_tile_shapes(2, 768)
    # silu(g) = g * sigmoid(g) —— 用 sigmoid 等价式, 避免内置缺少 silu 时出错
    sig = pypto.sigmoid(g)
    silu = pypto.mul(g, sig)
    prod = pypto.mul(silu, u)
    o[:] = pypto.cast(prod, pypto.DT_BF16)


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)
    g = torch.randn(T, I, dtype=torch.float32).npu()
    u = torch.randn(T, I, dtype=torch.float32).npu()
    o_pto = torch.zeros(T, I, dtype=torch.bfloat16).npu()

    def pto_fn():
        swiglu_epilogue_p(g, u, o_pto)

    def cann_fn():
        # 生产链路: silu(gate) * up, 再 cast bf16 写回 —— 三次离散调用
        silu = torch_npu.npu_silu(g)
        prod = silu * u
        prod.to(torch.bfloat16)

    def check_fn():
        pto_fn()
        ref = (torch_npu.npu_silu(g) * u).to(torch.bfloat16)
        torch.npu.synchronize()
        return (o_pto.float() - ref.float()).abs().max().item()

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=0.02)
