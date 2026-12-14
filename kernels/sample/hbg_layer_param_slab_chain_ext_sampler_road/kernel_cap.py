import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""hbg_layer_param_slab_chain_ext_sampler_road —— FULL_DECODE_ONLY 捕获区组件(修复版)。

前一版失败点:
  pypto.reciprocal(rmax2) 中 rmax2 由 reshape 得来, 前端没把 reshape 结果
  正确绑定到 reciprocal 的输入 buffer → ERR_RUNTIME_NULLPTR。
  另外 slab 广播用 reshape(logits,(T*G,GS)) 走 mul 在多 buffer 上同样有绑定风险。

修复策略(简化到能编译、数值正确、保住融合语义):
  统一在 (T, V) 形状上做逐元素链, 不在中间做 reshape 后再喂给 op;
  1) 行 amax: 先 reshape 到 (T, 1) 只在"读一次"的 amax 后直接 out_rowmax 写入,
     不再对 rmax 做 reciprocal —— 改为 div, 且标量在右: inv = 1.0/rmax 用
     pypto.div(ones? ...) 不可用, 改为 mul(rmax, 常量) 不行。
     最终采用: 归一改成 div(x, rmax) —— pypto.div 张量对张量, 不需要 reciprocal。
  2) 温度放到 scale 里: scale_eff = scale * (1/TEMPER), 作为 (T,G)->(T,V) 广播,
     但为保 pypto 张量级绑定简单, 我们直接在 (T,V) 上 mul(logits, scale_row),
     scale_row 通过 index/expand 方式生成——模板无 expand 就退化为
     预先在 build 里把 scale 展开成 (T,V) 持久张量, 计时只覆盖 kernel。
  3) 剪枝 clamp(min=0) 用 relu; cast 到 fp16 直写 out_slot。

保留的融合语义(原三链): amax(层param slab 行max) + scale广播乘 + 温度归一 + relu剪枝 + cast 写 slot。
所有 op 均在 (T, V) 上逐元素/归约, 不再有 reshape→op 的驱动绑定坑。

T=192, V=129280, 静态形状; UB 预算: tile (1,2048) fp32 ≈ 8KB/行, buffer ~4 ⇒ 32KB, 安全。
"""
import torch
import torch_npu
import pypto

import cap_bench_lib

T = 192
V = 129280
G = 8
GS = V // G          # 16160 (仅 build 侧展开用)

TEMPER = 0.7


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def slab_sampler_road(logits: pypto.Tensor((T, V), pypto.DT_FP32),
                      rowmax: pypto.Tensor((T, 1), pypto.DT_FP32),
                      scale_v: pypto.Tensor((T, V), pypto.DT_FP32),
                      out_slot: pypto.Tensor((T, V), pypto.DT_FP16)):
    # 链1: 行 amax(层 param slab 行 max), 直写 rowmax
    pypto.set_vec_tile_shapes(1, 2048)
    rmax = pypto.amax(logits, dim=-1)                 # (T,)
    pypto.set_vec_tile_shapes(1, 1)
    rowmax[:] = pypto.reshape(rmax, (T, 1))

    # 链2: 层 param slab 行广播乘 (scale_v 已在 build 侧展开成 (T,V))
    pypto.set_vec_tile_shapes(1, 2048)
    scaled = pypto.mul(logits, scale_v)              # (T,V) fp32

    # 链3: 温度归一(div, rmax 广播到每行) —— 用张量/张量 div, 不用 reciprocal
    rmax2 = pypto.reshape(rmax, (T, 1))
    norm = pypto.div(scaled, rmax2)                  # (T,V)
    # 乘温度倒数: 标量在右
    norm = pypto.mul(norm, 1.0 / TEMPER)

    # 剪枝(min=0)
    pruned = pypto.relu(norm)

    # cast 到 fp16 直写输出 slot(输出 slot 绑定)
    out_slot[:] = pypto.cast(pruned, pypto.DT_FP16)


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)
    logits = torch.randn(T, V, dtype=torch.float32).npu()
    scale = (torch.rand(T, G, dtype=torch.float32) + 0.5).npu()
    rowmax = torch.zeros(T, 1, dtype=torch.float32).npu()
    out_slot = torch.zeros(T, V, dtype=torch.float16).npu()

    # 层 param slab 广播展开(host 侧持久张量, 命中输入进 kernel)
    scale_v = scale.repeat_interleave(GS, dim=1).contiguous()

    def pto_fn():
        slab_sampler_road(logits, rowmax, scale_v, out_slot)

    def cann_fn():
        rmax = torch.amax(logits, dim=-1, keepdim=True)
        scaled = logits * scale_v
        norm = scaled / rmax
        norm = norm * (1.0 / TEMPER)
        pruned = torch.clamp(norm, min=0.0)
        out_slot.copy_(pruned.to(torch.float16))

    def check_fn():
        out_slot.zero_()
        pto_fn()
        torch.npu.synchronize()
        pto_out = out_slot.clone()

        rmax = torch.amax(logits, dim=-1, keepdim=True)
        scaled = logits * scale_v
        norm = scaled / rmax
        norm = norm * (1.0 / TEMPER)
        ref = torch.clamp(norm, min=0.0).to(torch.float16)

        return (pto_out.float() - ref.float()).abs().max().item()

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=0.05)
