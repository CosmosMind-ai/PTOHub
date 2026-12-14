import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""kernel_cap.py — mla_splitkv_merge_noquant_t6 (capture 生产挂点, T=24 capture 档)。

生产挂点: 替换 vllm-ascend MLA decode 的 SplitKV merge 段(原生 4 个 CANN 调用:
  lse_max / lse_exp_sum / split_weight_mul / split_o_sum)。整链由单 PTO launch 接管。
捕获口径: NPUGraph replay 纯设备时间(FULL_DECODE_ONLY)。

形状: T=24, SPLIT=4, HEAD_GROUP=8, D=512, fp32 全精度(HW 生产的 merge 段为 fp32)。

修复要点(相对上一版):
 - 去掉所有行级 python 循环 / 逐元素切片抽取 / pypto.full 当可写 buffer 的非法用法;
 - 改为整张量级单 kernel: amax/exp/sum 均带 keepdim, 逐 split 静态展开做加权和;
 - reshape 使用整张量, 避免 (1,1)->(1,) 的 shape 绑定触发 capacity 检查;
 - 顶部只 import 一次。
"""
import torch
import torch_npu
import pypto

import cap_bench_lib

T = 24
SPLIT = 4
HG = 8
D = 512
HGX = HG * D          # 4096
TOL = 2e-3


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def merge_p(lse: pypto.Tensor((T, SPLIT), pypto.DT_FP32),
            opart: pypto.Tensor((T, SPLIT, HG, D), pypto.DT_FP32),
            out: pypto.Tensor((T, HG, D), pypto.DT_FP32)):
    # ---- 阶段1: split 权重 (整张量, 无行循环) ----
    # set_vec_tile_shapes 作用于后续元素级 op; (T, SPLIT) = 96 元素, tile 取 (T, SPLIT)
    pypto.set_vec_tile_shapes(T, SPLIT)
    lmax = pypto.amax(lse, dim=-1, keepdim=True)       # (T, 1)
    e = pypto.exp(pypto.sub(lse, lmax))                # (T, SPLIT)
    denom = pypto.sum(e, dim=-1, keepdim=True)         # (T, 1)
    w = pypto.div(e, denom)                            # (T, SPLIT)

    # ---- 阶段2: 逐 split 静态展开加权和 ----
    # 每个 split 的 opart slice 是 (T, 1, HG, D) = 24*4096 = 98304 元素; 分 tile 处理
    pypto.set_vec_tile_shapes(1, 1, 8, 512)
    # reshape w 每个 split 列成 (T, 1, 1, 1) 以便广播到 (T, 1, HG, D)
    w0 = pypto.reshape(w[:, 0:1], (T, 1, 1, 1))
    w1 = pypto.reshape(w[:, 1:2], (T, 1, 1, 1))
    w2 = pypto.reshape(w[:, 2:3], (T, 1, 1, 1))
    w3 = pypto.reshape(w[:, 3:4], (T, 1, 1, 1))

    v0 = opart[:, 0:1, :, :]                            # (T, 1, HG, D)
    v1 = opart[:, 1:2, :, :]
    v2 = opart[:, 2:3, :, :]
    v3 = opart[:, 3:4, :, :]

    acc = pypto.add(
        pypto.add(pypto.mul(v0, w0), pypto.mul(v1, w1)),
        pypto.add(pypto.mul(v2, w2), pypto.mul(v3, w3)),
    )                                                    # (T, 1, HG, D)

    # 写回: reshape 成 (T, HG, D) 后整张量赋值
    out[:] = pypto.reshape(acc, (T, HG, D))


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)
    lse = torch.randn(T, SPLIT, dtype=torch.float32).npu() * 2.0
    opart = torch.randn(T, SPLIT, HG, D, dtype=torch.float32).npu()
    o_pto = torch.zeros(T, HG, D, dtype=torch.float32).npu()

    def pto_fn():
        merge_p(lse, opart, o_pto)

    def cann_fn():
        # 生产等价链: amax -> exp -> 归一化 -> 4-split 加权和 (全部在设备上)
        lmax = lse.amax(dim=-1, keepdim=True)
        w = torch.exp(lse - lmax)
        w = w / w.sum(dim=-1, keepdim=True)
        acc = torch.zeros(T, HG, D, dtype=torch.float32, device=lse.device)
        for s in range(SPLIT):
            acc = acc + opart[:, s] * w[:, s].view(T, 1, 1)
        return acc

    def check_fn():
        pto_fn()
        ref = cann_fn()
        torch.npu.synchronize()
        return (o_pto - ref).abs().max().item()

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=TOL)
