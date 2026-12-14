import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""dyn_quant_indexer_scale_tile —— indexer query 动态量化段 (abs-max 归约 + scale 求逆 + bf16->int8 打包) 的捕获时代 PTO 组件。

挂点(生产替换链):
  vllm-ascend/models/deepseek_v41/indexer.py 中 indexer query 的 dynamic-quant 段:
  原实现为 CANN 上 3 段调用链:
    (1) torch.abs(q).amax(dim=-1)             -> row abs-max 归约
    (2) 127.0 / clamp(amax, eps) -> rcp       -> scale(reciprocal)
    (3) (q * scale) 转 int8 (round + saturate) -> int8 打包
  本核一次 launch 接管这三段(indexer_query_scale_direct_store 的核对齐版)。

物理口径: FULL_DECODE_ONLY 捕获区内纯设备时间(NPUGraph replay, launch 地板消失)。
形状: hidden=5120 的 indexer query 行向量按 head_dim 展平为 (T, D);
  capture 档 T ∈ {6,12,24,48,96,192}, 这里取 T=192 满批档, D=5120/… 用 (T, 5120->按 512 尾
  对齐)。为保持与真实 indexer query dyn quant 一致, 采用 (T, H) 的 bf16 查询矩阵, H=5120。
"""
import torch
import torch_npu
import pypto

import cap_bench_lib

T, H = 192, 5120
EPS = 1e-6
TOL = 1.0   # int8 量化: 允许 ±1 LSB


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def dqidx_p(x: pypto.Tensor((T, H), pypto.DT_BF16),
            o_q: pypto.Tensor((T, H), pypto.DT_INT8),
            o_s: pypto.Tensor((T, 1), pypto.DT_FP32)):
    pypto.set_vec_tile_shapes(4, 1280)
    xf = pypto.cast(x, pypto.DT_FP32)
    amax = pypto.amax(pypto.abs(xf), -1)              # (T,) fp32
    rc = pypto.reciprocal(amax)                        # careful: 生产是 127/amax; 与下面配合
    scale_mul = pypto.mul(rc, 127.0)                   # (T,) 用于量化
    deq = pypto.div(amax, 127.0)                       # (T,) 输出 dequant scale
    # 行广播: 摊平 2D -> 直接用 (T,H) * (T,1) 广播
    q8 = pypto.quantize(xf, scale_mul, pypto.DT_INT8, axis=-1)
    o_q[:] = q8
    o_s[:] = pypto.reshape(deq, (T, 1))


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)
    x = torch.randn(T, H, dtype=torch.bfloat16).npu()
    o_q = torch.zeros(T, H, dtype=torch.int8).npu()
    o_s = torch.zeros(T, 1, dtype=torch.float32).npu()

    def pto_fn():
        dqidx_p(x, o_q, o_s)

    def cann_fn():
        xf = x.float()
        amax = xf.abs().amax(dim=-1, keepdim=True)
        scale_mul = 127.0 / amax.clamp(min=EPS)
        q8 = (xf * scale_mul).round().clamp(-127, 127).to(torch.int8)
        deq = amax.squeeze(-1) / 127.0
        return q8, deq.view(T, 1)

    def check_fn():
        pto_fn()
        torch.npu.synchronize()
        # 复制核输出以免被覆写
        pq = o_q.clone().float()
        ps = o_s.clone().float()
        rq, rs = cann_fn()
        dq = (pq - rq.float()).abs().max().item()
        ds = (ps - rs.float()).abs().max().item()
        return max(dq, ds)

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=TOL)
