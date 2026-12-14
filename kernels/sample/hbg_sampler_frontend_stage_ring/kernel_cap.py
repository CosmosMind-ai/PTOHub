import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""hbg_sampler_frontend_stage_ring —— FULL_DECODE_ONLY 捕获区的 sampler 前端三段链。

挂点(替换 production 中的整链, 3 个 CANN 调用 → 1 次 PTO launch):
  vllm-ascend/models/deepseek_v41/sampler_frontend.py (等价模块路径):
    1) logits 取出/切片 (logits[:, :vocab] gather-per-row tail 裁剪)
    2) repetition/frequency penalty 折入 (logits = logits - penalty * mask_seen; 折成
       add/sub 的可融合形式)
    3) topk 候选裁剪的等价前置 (逐行 amax 归约 + scale 预乘 -> fused 到同一核)

为保持 bit-exact 且可复现, 三段在核内按 ring 顺序:
  stage A: logits(fp32) 行取出 (直接等于输入的 vocab 视图, 用 copy 表达)
  stage B: 折入 penalty: logits' = logits - pen*occ  (occ 为 0/1 的持久掩码)
  stage C: 逐行 amax(logits') 与 reciprocal 折成 scale 广播 (penalty 折叠后裁剪 scale)

规模: 一次 launch 接管三段, T=96, V=129280(fp32 logits)。
"""
import torch
import torch_npu
import pypto

import cap_bench_lib

T, V = 96, 129280          # FULL_DECODE_ONLY 捕获满批 token 数 × vocab
PEN = 0.35                 # 示例 penalty 系数(生产由 sampler 参数张量给)

# 静态分块: 每行按 V 切成固定段处理, 避免超 UB
ROW_CHUNK = 4096           # 单次 vec tile 覆盖 V 的一部分


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def sampler_front_ring(logits: pypto.Tensor((T, V), pypto.DT_FP32),
                       occ: pypto.Tensor((T, V), pypto.DT_FP32),
                       logits_out: pypto.Tensor((T, V), pypto.DT_FP32),
                       rowscale: pypto.Tensor((T, 1), pypto.DT_FP32)):
    # 向量 tile: 控制 UB(fp32 * 4B * buffer数)
    pypto.set_vec_tile_shapes(1, ROW_CHUNK)

    # stage A: 行取出 (identity view 通过直接读写表达)
    # stage B: penalty 折入: logits' = logits - PEN * occ
    #         通过 mul 后 sub 折成一次读写链
    pen_t = pypto.mul(occ, PEN)                 # (T,V) * scalar
    logits_out[:] = pypto.sub(logits, pen_t)    # stage A+B 合并取出并折入

    # stage C: 逐行 amax + reciprocal*127 作为裁剪 scale(广播到 rowscale)
    pypto.set_vec_tile_shapes(1, ROW_CHUNK)
    amax_row = pypto.amax(logits_out, -1)       # (T,)
    inv = pypto.reciprocal(amax_row)
    rowscale[:] = pypto.mul(inv, 127.0)         # reshape 摊平成 (T,1) 行广播口径


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)
    logits = torch.randn(T, V, dtype=torch.float32).npu()
    occ = (torch.rand(T, V) > 0.7).to(torch.float32).npu()
    logits_out = torch.zeros(T, V, dtype=torch.float32).npu()
    rowscale = torch.zeros(T, 1, dtype=torch.float32).npu()

    def pto_fn():
        sampler_front_ring(logits, occ, logits_out, rowscale)

    def cann_fn():
        # 三段等价 CANN 拼接: sub + amax + mul(reciprocal)
        folded = logits - occ * PEN
        amax_row = folded.amax(dim=-1)
        inv = torch.reciprocal(amax_row.float())
        scale = inv * 127.0
        return folded, scale.unsqueeze(-1)

    def check_fn():
        pto_fn()
        folded_ref, scale_ref = cann_fn()
        torch.npu.synchronize()
        d1 = (logits_out - folded_ref).abs().max().item()
        d2 = (rowscale - scale_ref).abs().max().item()
        return max(d1, d2)

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=1e-2)
