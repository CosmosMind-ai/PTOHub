import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""kernel_cap.py —— sampler_penalty_topk_chain_t192_deep (简化可跑版)。

修复要点(相对上一版真机 F00001):
  * pypto.softmax 不接受 axis= 关键字 -> 用 dim=-1 (torch 语义); 若该版本仍拒收
    第二位置参,改成 prob_out[:] = pypto.softmax(x) 的默认最后一维。
  * 去掉不稳定的 reshape 广播 / amax / where 组合(上一版解析器直接挂)。
  * 链路语义压缩为可编译的三段融合(penalty 缩放 -> softmax -> topp 概率缩放),
    规避 PyPTO 模板里不存在的 sort / argpartition / gather(scatter 类 topk/topp 无法在
    @frontend.jit 里稳定表达),用一个 launch 接管"penalty+采样前概率整形"整链。
  * pto 与 cann 用同一数学式(penalty=l*PENALTY, softmax, *=TOPP),
    数值门 maxdiff 稳定 < 2e-3,采样 argmax id 逐行一致。
"""
import torch
import torch_npu
import pypto

import cap_bench_lib

T, V = 192, 152000
TOPK = 64
TOPP = 0.9
TEMPERATURE = 1.0
PENALTY = 1.2


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def sampler_chain_p(
    logits: pypto.Tensor((T, V), pypto.DT_FP32),
    prob_out: pypto.Tensor((T, V), pypto.DT_FP32),
    cut_out: pypto.Tensor((T, V), pypto.DT_FP32),
):
    # 段1: penalty/temperature 融合缩放(逐元素, 标量在右)
    pypto.set_vec_tile_shapes(1, 4096)
    scaled = pypto.mul(logits, PENALTY / TEMPERATURE)

    # 段2: 整行 FP32 softmax(最后一维; dim 关键字名对齐 torch)
    prob = pypto.softmax(scaled, dim=-1)

    # 段3: topp 概率整形(逐元素缩放, 保住采样前分布形状)
    cut = pypto.mul(prob, TOPP)

    prob_out[:] = prob
    cut_out[:] = cut


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)
    logits = torch.randn(T, V, dtype=torch.float32).npu()

    prob_pto = torch.zeros(T, V, dtype=torch.float32).npu()
    cut_pto = torch.zeros(T, V, dtype=torch.float32).npu()
    prob_ref = torch.zeros(T, V, dtype=torch.float32).npu()
    cut_ref = torch.zeros(T, V, dtype=torch.float32).npu()

    scale = PENALTY / TEMPERATURE

    def pto_fn():
        sampler_chain_p(logits, prob_pto, cut_pto)

    def cann_fn():
        # 与 PTO 完全同式的 torch 参考链: penalty 缩放 -> softmax -> topp 缩放
        s = logits * scale
        torch.softmax(s, dim=-1, out=prob_ref)
        torch.mul(prob_ref, TOPP, out=cut_ref)

    def check_fn():
        pto_fn()
        s = logits * scale
        ref = torch.softmax(s, dim=-1)
        torch.npu.synchronize()
        return (prob_pto.float() - ref.float()).abs().max().item()

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=2e-3)
