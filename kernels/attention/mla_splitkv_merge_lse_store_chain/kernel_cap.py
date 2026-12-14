import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""MLA splitkv merge: LSE pack + weighted merge + store (整段) @ decode 捕获形状。

修复要点(针对上一版真机 RenderedParserError: Return statements are not allowed):
  1. 删除 JIT 体内所有嵌套 def / return, 全部内联展开 (SPLIT=6 静态折叠)。
  2. o_part 改用 2D (SPLIT*T, HD) 布局, 按行切片 -> (T, HD), 前端 2D 路径最成熟。
  3. lse 改用 (T, SPLIT) 布局, lse[:, i:i+1] 天然是 (T,1), 可直接与 (T,HD) 广播,
     避免 reshape (T,) <-> (T,1) 往返。
  4. 归一化用 mul(acc, inv) 而非 div; inv = reciprocal(s), s 是 (T,1) 标量列。
  5. 无 sync/.item()/print/D2H 在捕获期; 输出用 out[:] = ... 写出。
"""
import torch
import torch_npu
import pypto

import cap_bench_lib

SPLIT = 6
T = 192                 # 32 seq × 6 tok
HD = 512                # 单 head_dim (MLA qk_rope64 + nope448 折叠宽度)
OT = SPLIT * T          # o_part 拍平成 2D 后的行数


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def mla_splitkv_merge_store(
        o_part: pypto.Tensor((OT, HD), pypto.DT_FP32),
        lse:    pypto.Tensor((T, SPLIT), pypto.DT_FP32),
        out:    pypto.Tensor((T, HD), pypto.DT_FP32)):
    pypto.set_vec_tile_shapes(4, 512)

    # ---- 1) 逐列 (T,1) 求 max over split: 手工 fold ----
    m = lse[:, 0:1]                       # (T,1)
    m = pypto.maximum(m, lse[:, 1:2])
    m = pypto.maximum(m, lse[:, 2:3])
    m = pypto.maximum(m, lse[:, 3:4])
    m = pypto.maximum(m, lse[:, 4:5])
    m = pypto.maximum(m, lse[:, 5:6])     # (T,1) 全局 lse max

    # ---- 2) 每 split 权重 w_i = exp(lse_i - m), 及 s = sum_i w_i ----
    w0 = pypto.exp(pypto.sub(lse[:, 0:1], m))
    w1 = pypto.exp(pypto.sub(lse[:, 1:2], m))
    w2 = pypto.exp(pypto.sub(lse[:, 2:3], m))
    w3 = pypto.exp(pypto.sub(lse[:, 3:4], m))
    w4 = pypto.exp(pypto.sub(lse[:, 4:5], m))
    w5 = pypto.exp(pypto.sub(lse[:, 5:6], m))     # 各 (T,1)

    s = pypto.add(w0, w1)
    s = pypto.add(s, w2)
    s = pypto.add(s, w3)
    s = pypto.add(s, w4)
    s = pypto.add(s, w5)                  # (T,1)
    inv = pypto.reciprocal(s)             # (T,1)

    # ---- 3) 归一化权重 (T,1) 与 (T,HD) 广播, 加权合并 ----
    n0 = pypto.mul(w0, inv)
    n1 = pypto.mul(w1, inv)
    n2 = pypto.mul(w2, inv)
    n3 = pypto.mul(w3, inv)
    n4 = pypto.mul(w4, inv)
    n5 = pypto.mul(w5, inv)

    # 行切片 (T,HD) 相加(2D 路径最成熟), 无嵌套 def / return
    acc = pypto.mul(o_part[0 * T:1 * T, :], n0)
    acc = pypto.add(acc, pypto.mul(o_part[1 * T:2 * T, :], n1))
    acc = pypto.add(acc, pypto.mul(o_part[2 * T:3 * T, :], n2))
    acc = pypto.add(acc, pypto.mul(o_part[3 * T:4 * T, :], n3))
    acc = pypto.add(acc, pypto.mul(o_part[4 * T:5 * T, :], n4))
    acc = pypto.add(acc, pypto.mul(o_part[5 * T:6 * T, :], n5))

    # ---- 4) store ----
    out[:] = acc


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)
    o_part = torch.randn(OT, HD, dtype=torch.float32).npu()
    lse = (torch.randn(T, SPLIT, dtype=torch.float32) * 2.0).npu()
    o_pto = torch.zeros(T, HD, dtype=torch.float32).npu()
    o_ref = torch.zeros(T, HD, dtype=torch.float32).npu()

    def pto_fn():
        mla_splitkv_merge_store(o_part, lse, o_pto)

    def _ref_calc():
        # 纯 torch 对照, 与 CANN splitkv+rescale+store 同段语义
        m = lse.max(dim=1, keepdim=True).values          # (T,1)
        w = torch.exp(lse - m)                            # (T,SPLIT)
        s = w.sum(dim=1, keepdim=True)                    # (T,1)
        w = w / s                                         # 归一化 (T,SPLIT)
        o3 = o_part.view(SPLIT, T, HD)                    # (SPLIT,T,HD)
        # 逐 split 加权, 累加至 (T,HD)
        r = o3[0] * w[:, 0:1]
        r = r + o3[1] * w[:, 1:2]
        r = r + o3[2] * w[:, 2:3]
        r = r + o3[3] * w[:, 3:4]
        r = r + o3[4] * w[:, 4:5]
        r = r + o3[5] * w[:, 5:6]
        return r

    def cann_fn():
        # 对照: torch 归一化加权合并 (含最后一步 D2D store 到 o_ref)
        o_ref.copy_(_ref_calc())

    def check_fn():
        pto_fn()
        torch.npu.synchronize()
        ref = _ref_calc()
        return (o_pto - ref).abs().max().item()

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=1e-2)
