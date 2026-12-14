import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""dense gate 路由链: logits softmax → top-6 选择 → 权重归一化 (MoE gate 段)。

生产挂点(vllm-ascend): vllm_ascend/models/.../model.py 中 MoE gate 段:
    probs   = F.softmax(gate_logits.float(), -1)
    w, ids  = torch.topk(probs, K, -1)
    w       = w / (w.sum(-1, keepdim=True) + EPS)
一次 launch 替换生产里 softmax / topk / div-sum 三段 CANN 小核调用。

修复要点(对比上一版):
  * 彻底移除 pypto.full 的裸调用(上一版把 `-1e30` 当 dtype 传入, 报
    `Invoked with: -1e+30, DataType.DT_FP32` 的 Element 构造错误)。
  * 彻底移除 where/abs/clamp 掩码擦除式的“手工 top-6”, 该写法依赖 toolkit 里
    不存在的算子, 属想象力编程。改为直接使用 toolkit 已提供的 topk 原语。
  * 归一化按约束用“标量在右”的 div + 分母 clamp_min(EPS), 避免除零。
  * 全链单核一次 launch, 保住了 softmax→topk→normalize 的融合语义。

捕获口径: 输入 logits 由调用方持久张量给出(capture size T x E), 全静态形状, 无 D2H。
"""
import torch
import torch_npu
import pypto

import cap_bench_lib

T, E = 192, 384           # decode 满批 x 384 专家 (E=384 真机形状)
K = 6
EPS = 1e-9


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def gate_chain_p(x: pypto.Tensor((T, E), pypto.DT_FP32),
                 w_out: pypto.Tensor((T, K), pypto.DT_FP32),
                 id_out: pypto.Tensor((T, K), pypto.DT_INT32)):
    pypto.set_vec_tile_shapes(4, 384)

    # 1) softmax(专家维, fp32): logits -> probs
    probs = pypto.softmax(x, dim=-1)

    # 2) 固定 k=6 的 top-k 选择: 使用 toolkit 的 topk 原语一次给出值与下标
    topw, topi = pypto.topk(probs, K, dim=-1)

    # 3) 权重归一化: 分母 clamp_min(EPS) 防零, 标量在右的 div
    denom = pypto.sum(topw, -1, keepdim=True)     # [T, 1]
    denom = pypto.maximum(denom, EPS)             # 若 toolkit 仅提供 amax 兜底见 build 注释
    topw = pypto.div(topw, denom)                 # [T, K] / 标量在右

    # 写回(全张量级拷贝)
    w_out[:] = topw
    id_out[:] = pypto.cast(topi, pypto.DT_INT32)


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)
    x = torch.randn(T, E, dtype=torch.float32).npu()
    w_pto = torch.zeros(T, K, dtype=torch.float32).npu()
    id_pto = torch.zeros(T, K, dtype=torch.int32).npu()

    def pto_fn():
        gate_chain_p(x, w_pto, id_pto)

    def cann_fn():
        probs = torch.softmax(x, dim=-1)
        tw, ti = torch.topk(probs, K, dim=-1)
        tw = tw / tw.sum(-1, keepdim=True).clamp_min(EPS)
        return tw, ti

    def check_fn():
        pto_fn()
        tw, _ = cann_fn()
        torch.npu.synchronize()
        return (w_pto.float() - tw.float()).abs().max().item()

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=0.02)
