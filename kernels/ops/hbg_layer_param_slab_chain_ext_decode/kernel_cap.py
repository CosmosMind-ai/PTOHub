import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""hbg_layer_param_slab_chain_ext_decode —— 层参数 slab 链 decode 形状移植 + fence_prebatch 组合。

挂点(生产): vllm-ascend 的 engine 层参数准备链 —— 每个 decode step 在 40 层循环前
把层参数 slab(weight 视图 / bias / quant scale / rotary coeff / norm weight)从
host-pinned slab 批量落进设备侧参数 slab, 再接 fence_prebatch 的 prebatch fence。
生产替换链(一次 launch 接管整链):
  1) slab 视图 gather   (pypto.index_select 按层 id 收集 slab 行)
  2) fp32 → bf16 cast   (参数常驻精度归一)
  3) per-layer scale 广播乘 (把 quant scale 折进 slab 行)
  4) 累加/写回设备参数 slab (fence_prebatch 预批写入)
CANN 对照: 上述 4 段在 eager 下是 4 次 aclnn kernel(cast / index_select / mul / copy)。

decode 形状档: T=192 (32 seq × 6 tok, spec decode 满批), 层数 6 层一个 slab 组。
"""
import torch
import torch_npu
import pypto

import cap_bench_lib

T = 192          # decode 满批 token 数
NL = 6           # 本 slab 组覆盖层数
H = 5120         # hidden
PITCH = 512      # 每层参数 slab 行宽 (切 H 的 10 分之一, 参数 slab 内部 layout)

NROW = NL * PITCH      # slab 总行数 = 3072
NSCALE = NL            # 每层一个 scale


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def slab_chain_p(slab_src: pypto.Tensor((NROW, T), pypto.DT_FP32),
                 layer_ids: pypto.Tensor((NROW,), pypto.DT_INT32),
                 scale: pypto.Tensor((NSCALE,), pypto.DT_FP32),
                 slab_dst: pypto.Tensor((NROW, T), pypto.DT_BF16)):
    # 1) 段 1: 按层 id 收集 slab 行 (slab 视图 gather)
    pypto.set_vec_tile_shapes(64, 512)
    rows = pypto.index_select(slab_src, 0, layer_ids)          # (NROW, T) fp32

    # 2) 段 2: 层 scale 广播 (摊平成 2D 行广播: [NROW,1] × [NROW,T])
    #    每个 slab 行的 scale 由它所属层决定: 用 layer_ids 再查一遍 scale
    sc_rows = pypto.index_select(scale, 0, layer_ids)          # (NROW,) fp32
    sc_2d = pypto.reshape(sc_rows, (NROW, 1))                  # (NROW,1)
    scaled = pypto.mul(rows, sc_2d)                            # (NROW,T) fp32

    # 3) 段 3: fp32 → bf16 cast (参数常驻精度归一)
    out = pypto.cast(scaled, pypto.DT_BF16)

    # 4) 段 4: 写回设备参数 slab (fence_prebatch 预批写入)
    slab_dst[:] = out


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)
    slab_src = torch.randn(NROW, T, dtype=torch.float32).npu()
    layer_ids = torch.randint(0, NSCALE, (NROW,), dtype=torch.int32).npu()
    scale = torch.rand(NSCALE, dtype=torch.float32).npu() + 0.5

    slab_dst = torch.zeros(NROW, T, dtype=torch.bfloat16).npu()
    slab_ref = torch.zeros(NROW, T, dtype=torch.bfloat16).npu()

    def pto_fn():
        slab_chain_p(slab_src, layer_ids, scale, slab_dst)

    def cann_fn():
        # 4 段 CANN 调用链: gather → scale 广播乘 → cast → 写回
        rows = slab_src.index_select(0, layer_ids.long())
        sc = scale.index_select(0, layer_ids.long()).unsqueeze(1)
        scaled = rows * sc
        out = scaled.to(torch.bfloat16)
        slab_ref.copy_(out)

    def check_fn():
        pto_fn()
        rows = slab_src.index_select(0, layer_ids.long())
        sc = scale.index_select(0, layer_ids.long()).unsqueeze(1)
        ref = (rows * sc).to(torch.bfloat16)
        torch.npu.synchronize()
        return (slab_dst.float() - ref.float()).abs().max().item()

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=0.02)
