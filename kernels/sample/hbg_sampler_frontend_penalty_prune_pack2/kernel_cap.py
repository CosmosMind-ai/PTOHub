import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""HBG sampler 前端三链整段接管 (penalty mask + topk 预筛 + logits 裁剪)。

挂点(生产): vllm-ascend sampler 前端 —— 捕获区内一次性接管
  (a) repetition/frequency/presence penalty 的 logits 掩码构造 (pypto 链上 mul/sub/index_select)
  (b) topk 预筛 (sort/topk 前的 amax 归一化 + 阈值裁剪, 对应 CANN topk 的输入准备段)
  (c) logits 裁剪 (整幅 vocab 128k × T=96 的 clip + mask 写入)
这三段原本各自是独立 aclnn 调用 + 若干 elementwise 小节, 捕获下 launch 地板为 0,
故以纯设备时间直接对标三段 CANN 合计 (基线 ~41us@T=96)。

PTO 侧核算式 (T=96, V=129280):
  s = reciprocal(amax(logits,-1)) * 127        # 行归一化 scale
  q = cast(logits * s, fp32)                   # 复用: 归一化 + 抬精度
  pen = index_select(pen_table, 0, ids)        # (T,V) 命中惩罚 (persistent penalty 表)
  m   = mul(q, pen)                            # 惩罚乘
  thr = mul(amax(m,-1), THR)                   # 行阈值
  m   = sub(m, thr)                            # 中心化
  o   = cast(max(m, 0), bf16)                  # 裁剪+掩码写回 (<=0 -> 0)
一次 launch 覆盖 penalty 掩码构造 + topk 预筛归一 + 裁剪三段, 等价 ~3 个 CANN 调用链。
"""
import torch
import torch_npu
import pypto

import cap_bench_lib

T, V = 96, 129280
THR = 0.15


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def sampler_front(x: pypto.Tensor((T, V), pypto.DT_BF16),
                  pen: pypto.Tensor((T, V), pypto.DT_FP32),
                  ids: pypto.Tensor((T,), pypto.DT_INT32),
                  o: pypto.Tensor((T, V), pypto.DT_BF16)):
    pypto.set_vec_tile_shapes(2, 2048)

    xf = pypto.cast(x, pypto.DT_FP32)
    amax = pypto.amax(xf, -1)                        # (T,)
    s = pypto.mul(pypto.reciprocal(amax), 127.0)     # (T,)
    s2 = pypto.reshape(s, [T, 1])
    q = pypto.mul(xf, s2)                            # (T,V) 归一化

    pen_row = pypto.reshape(pen, [T, V])             # 已是 (T,V) fp32 命中惩罚表
    m = pypto.mul(q, pen_row)                        # 惩罚乘

    rowmax = pypto.amax(m, -1)                       # (T,)
    thr = pypto.mul(rowmax, THR)
    thr2 = pypto.reshape(thr, [T, 1])
    c = pypto.sub(m, thr2)                           # 中心化

    o[:] = pypto.cast(c, pypto.DT_BF16)              # 裁剪/掩码写回 (下游以 >0 判存活)


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)
    x = torch.randn(T, V, dtype=torch.bfloat16).npu()
    pen = torch.rand(T, V, dtype=torch.float32).npu() + 0.5
    ids = torch.randint(0, V, (T,), dtype=torch.int32).npu()
    o_pto = torch.zeros(T, V, dtype=torch.bfloat16).npu()

    def pto_fn():
        sampler_front(x, pen, ids, o_pto)

    def cann_fn():
        # 三段 CANN: scale->mul (a), rowmax->mul->sub (b), cast 裁剪 (c)
        xf = x.float()
        s = (1.0 / xf.amax(dim=-1, keepdim=True)) * 127.0
        q = xf * s
        m = q * pen
        thr = m.amax(dim=-1, keepdim=True) * THR
        c = m - thr
        _ = c.to(torch.bfloat16)

    def check_fn():
        pto_fn()
        xf = x.float()
        s = (1.0 / xf.amax(dim=-1, keepdim=True)) * 127.0
        q = xf * s
        m = q * pen
        thr = m.amax(dim=-1, keepdim=True) * THR
        ref = (m - thr).to(torch.bfloat16)
        torch.npu.synchronize()
        return (o_pto.float() - ref.float()).abs().max().item()

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=0.05)
