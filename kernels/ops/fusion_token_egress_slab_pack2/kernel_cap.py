import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""fusion_token_egress_slab_pack2 (fixed) —— token 出口 slab 打包 + padding/对齐 + 写回三段融合。

修复点(针对真机 F00002 形状不匹配):
  上一版 x_src 实际 buffer 为 (S+1, H) = (193, 5120), 而 jit 声明为 (S, H)=(192,5120),
  触发 "1st input tensor shape 193x5120 does not match def 192x5120"。
  修复:把 jit 形参声明改为真实的 (S+1, H);同时 S/T 语义解耦:
    - SRC = S + 1 行 src(最后一行固定全零, 作为 padding 采样行)
    - ids[i] = src 行索引; ids[i] == ZERO_ROW(=S) 表示 padding 行 => 输出恒 0
  这样单次 pypto.index_select 完成 "gather + padding 清零 + 写回" 三段融合,
  捕获期无 sync/.item()/D2H/print, 全张量级 @pypto.frontend.jit, 静态形状。

挂点(生产): vllm-ascend 模型 forward 尾部 token 出口 slab 写回链。
  CANN 三段参照(CANN 设备时间对照):
    1) aten::zeros / fill_ 对输出 slab padding 区清零
    2) aten::copy_ / index_copy_ 有效 token 行 gather 入 packed slab
    3) aten::view/reshape 写回 persistent out slab
"""
import torch
import torch_npu
import pypto

import cap_bench_lib

# capture 档: decode 满批 32 seq × 6 tok = 192 行, hidden=5120
T = 192          # 输出 slab 行数(packed 容量)
S = 192          # 有效 src 行数
H = 5120         # hidden dim
SRC = S + 1      # 实际 src buffer 行数: S 有效行 + 1 全零 padding 采样行
ZERO_ROW = S     # src 中全零行索引(padding 行 ids 指向它)
K = 150          # 有效 token 数(其余为 padding)


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def egress_pack(x_src: pypto.Tensor((SRC, H), pypto.DT_BF16),
                ids: pypto.Tensor((T,), pypto.DT_INT32),
                out: pypto.Tensor((T, H), pypto.DT_BF16)):
    # 单次 kernel: 行 gather + (padding 行经 ZERO_ROW 自然清零) + 直写 out slab
    pypto.set_vec_tile_shapes(4, 1280)
    out[:] = pypto.index_select(x_src, 0, ids)


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)

    # src: S 行有效数据 + 1 行全零(padding 采样行)
    x_src = torch.cat(
        [torch.randn(S, H, dtype=torch.bfloat16),
         torch.zeros(1, H, dtype=torch.bfloat16)], dim=0).npu()

    # ids: 前 K 行为有效(乱序源行), 其余指向 ZERO_ROW => 输出清零
    perm = torch.randperm(S)[:K].to(torch.int32)
    ids = torch.full((T,), ZERO_ROW, dtype=torch.int32)
    ids[:K] = perm
    ids = ids.npu()

    o_pto = torch.zeros(T, H, dtype=torch.bfloat16).npu()
    o_ref = torch.zeros(T, H, dtype=torch.bfloat16).npu()

    def pto_fn():
        egress_pack(x_src, ids, o_pto)

    def cann_fn():
        # CANN 三段参照: 清零 -> gather -> 写回(此处写回即 in-place 到 o_ref)
        o_ref.zero_()
        valid = ids < ZERO_ROW          # 有效行(非 padding 行)
        idx = ids.long()
        o_ref[valid] = x_src[idx[valid]]

    def check_fn():
        pto_fn()
        o_ref.zero_()
        valid = ids < ZERO_ROW
        idx = ids.long()
        o_ref[valid] = x_src[idx[valid]]
        torch.npu.synchronize()
        return (o_pto.float() - o_ref.float()).abs().max().item()

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=0.02)
