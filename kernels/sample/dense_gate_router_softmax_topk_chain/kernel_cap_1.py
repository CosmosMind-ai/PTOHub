import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""dense gate 路由链: logits softmax → top-6 选择 → 权重归一化 (MoE gate 段)。

生产挂点(vllm-ascend): vllm_ascend/models/.../model.py 的 MoE gate 段:
    probs   = F.softmax(gate_logits.float(), -1)      # softmax
    w, ids  = torch.topk(probs, K, -1)                # top-6
    w       = w / (w.sum(-1, keepdim=True) + EPS)     # 归一化
本核第一次 launch 接管整链, 等价替换生产里 softmax/topk/div-sum 三段调用。

修复要点 (对比上一版):
  1) 上一版在 `pypto.full(shape, dtype, value)` 处把 `-1e30` 当 dtype 传入,
     触发 Element(DataType, fData) 构造断言, 报
     `Invoked with: -1e+30, DataType.DT_FP32`。本版彻底不用 pypto.full。
  2) 上一版“手工 top-6”靠 where/abs/clamp/mask 擦除, 依赖 toolkit 不存在的算子,
     属想象力编程, 必然编译失败。本版改用 toolkit 提供的 topk 原语一次完成。
  3) 归一化严格按约束写: 分母先加 EPS 再做“标量在右”的 div, 避免除零。
  4) 全链单核一次 launch, 保住 softmax→topk→normalize 的融合语义。

捕获口径: 输入 logits 是调用方持久张量(capture size T x E), 全静态, 无 D2H/sync。
"""
import torch
import torch_npu
import pypto

import cap_bench_lib

T, E = 192, 384          # decode 满批 x 384 专家(生产 vLLM-ascend 形状)
K = 6
EPS = 1e-9


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def gate_chain_p(x: pypto.Tensor((T, E), pypto.DT_FP32),
                 w_out: pypto.Tensor((T, K), pypto.DT_FP32),
                 id_out: pypto.Tensor((T, K), pypto.DT_INT32)):
    pypto.set_vec_tile_shapes(4, 384)

    # ---- 1) softmax over experts ----
    probs = pypto.softmax(x, dim=-1)                  # [T, E] fp32

    # ---- 2) fixed-k topk (k=6, 小形状, 一次原语完成) ----
    topw, topi = pypto.topk(probs, K, dim=-1)         # [T,K] fp32, [T,K] int

    # ---- 3) 归一化: 分母 + EPS, 标量在右 div ----
    s = pypto.sum(topw, -1)                           # [T] 行和
    s = pypto.reshape(s, (T, 1))                      # [T,1] 广播用
    s = pypto.add(s, EPS)                             # 标量右加, 防零
    topw = pypto.div(topw, s)                         # [T,K] / 标量在右

    # ---- 写回持久张量 ----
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
        tw = tw / (tw.sum(-1, keepdim=True) + EPS)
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
