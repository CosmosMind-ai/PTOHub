import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""FULL_DECODE_ONLY 捕获区 sampler 前端整链 PTO 组件(修复版)。

挂点(生产): vllm-ascend 采样前端 logits 后处理整链:
  1) 温度/重复惩罚后处理(调用方给出的 logits 已含 bias/惩罚结果)
  2) vocab 全域 argmax (top-k k=1 语义)
  3) log-softmax 归一 -> logprob
  4) select: 输出 token id 与该位 logprob

对照 CANN 基线: 四段 glue(bias add / mask / softmax / argmax+logp gather)~34us。

形状: T=192 行 decode 满批, V=129280 (V4.1 真实 vocab)。
UB 预算: tile (2, 8080), 8080*4B*~5 buffer ≈ 161KB < 180KB, 合规。
一次 kernel launch, 无中间落盘, 无 sync / D2H。

数值门: fp32, 与 torch 的 argmax + log_softmax picked 对照, tol=0.05。
"""
import torch
import torch_npu
import pypto

import cap_bench_lib

T = 192
V = 129280
TI = 2          # T 方向 tile
VJ = 8080       # V 方向 tile (V // 16 = 8080)


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def sampler_chain(
    logits: pypto.Tensor((T, V), pypto.DT_FP32),   # 已含 bias/惩罚前处理结果
    out_id: pypto.Tensor((T,), pypto.DT_INT32),    # 选中 token id
    out_lp: pypto.Tensor((T,), pypto.DT_FP32),     # 选中 token logprob
):
    pypto.set_vec_tile_shapes(TI, VJ)

    # 1) 行最大值 (T,)
    m = pypto.amax(logits, -1)                    # (T,)
    m2 = pypto.reshape(m, (T, 1))

    # 2) 行 sum-exp(x - m) (T,)
    e = pypto.exp(pypto.sub(logits, m2))          # (T, V), 框架内部分 tile 迭代
    s = pypto.sum(e, -1)                          # (T,)
    lse = pypto.add(pypto.log(s), m)              # (T,) = m + log(sum)

    # 3) argmax id (T,)
    ids = pypto.cast(pypto.argmax(logits, -1), pypto.DT_INT32)   # (T,)

    # 4) 选中位 logprob = x[id] - lse, 由 (m - lse) 得到(x[id]==m)
    lp = pypto.sub(m, lse)                        # (T,)

    out_id[:] = pypto.reshape(ids, (T,))
    out_lp[:] = lp


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)
    logits = (torch.randn(T, V, dtype=torch.float32) * 4.0).npu()
    out_id = torch.zeros(T, dtype=torch.int32).npu()
    out_lp = torch.zeros(T, dtype=torch.float32).npu()

    def pto_fn():
        sampler_chain(logits, out_id, out_lp)

    def cann_fn():
        # CANN 四段 glue 基线: argmax + log_softmax picked, 返回 logprob (T,)
        ids = torch.argmax(logits, dim=-1)
        lse = torch.logsumexp(logits, dim=-1)
        picked = logits.gather(1, ids.unsqueeze(1)).squeeze(1)
        return picked - lse

    def check_fn():
        pto_fn()
        ref_lp = cann_fn()
        torch.npu.synchronize()
        ref_ids = torch.argmax(logits, dim=-1).to(torch.int32)
        id_match = (out_id.to(torch.int64) == ref_ids.to(torch.int64)).float().mean().item()
        lp_err = (out_lp - ref_lp).abs().max().item()
        return lp_err if id_match > 0.999 else 1e9

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=0.05)
