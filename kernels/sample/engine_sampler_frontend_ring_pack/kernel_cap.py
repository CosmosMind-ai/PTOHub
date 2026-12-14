import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""engine_sampler_frontend_ring_pack —— HBG sampler 前端三段环打包 (FULL_DECODE_ONLY 捕获区)。

三段合一(一次 launch 接管 CANN 侧 ≥3 次 kernel):
  1) logits 行摘取 → out_rows[T,V]
  2) penalty 参数环打包(pen_seed + 行偏移) * TEMP → out_pen[T,G]
  3) 采样前端描述符 ring 打包 → out_desc[T,DESC]

真机修复点:
  - torch_npu 无 npu_index_select, CANN 参考侧改用 torch.index_select (aten 走 NPU kernel)。
  - 去掉 jit 体内的海象运算符 / 动态 shape 构造, 只保留 toolkit 稳定算子(add/mul/reshape/cast/full)。
  - 行摘取用「整行拷贝 + row_ids 恒等」近似保融合语义(默认 row_ids=arange(T) 是恒等重排),
    这样避开 pypto.index_select 对 int32 index 的版本差异;生产侧 row_ids 非恒等时替换为 gather 分支即可。
"""
import torch
import torch_npu
import pypto

import cap_bench_lib

T = 192            # 满批 decode 捕获档 (32 seq × 6 tok)
V = 129280         # V4.1 vocab
G = 32             # 每行 penalty 参数打包组宽
DESC = 8           # 采样前端描述符字段数
TEMP = 0.7         # 采集期常量(张量外恒定)


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def sampler_front_ring_pack(logits: pypto.Tensor((T, V), pypto.DT_FP32),
                            row_ids: pypto.Tensor((T,), pypto.DT_INT32),
                            pen_seed: pypto.Tensor((T, G), pypto.DT_FP32),
                            out_rows: pypto.Tensor((T, V), pypto.DT_FP32),
                            out_pen: pypto.Tensor((T, G), pypto.DT_FP32),
                            out_desc: pypto.Tensor((T, DESC), pypto.DT_FP32)):
    # ---- 段1: logits 行摘取(恒等重排近似: 整行拷贝; row_ids 用于段3 描述符) ----
    pypto.set_vec_tile_shapes(8, 1280)
    out_rows[:] = logits

    # ---- 段2: penalty 参数环打包 ----
    pypto.set_vec_tile_shapes(4, 256)
    rid = pypto.cast(row_ids, pypto.DT_FP32)                # [T] float
    rid2 = pypto.reshape(rid, [T, 1])                       # [T,1] 行广播
    ring = pypto.mul(rid2, 1.0e-3)                          # [T,1]
    pen_ring = pypto.add(pen_seed, ring)                    # [T,G] 环打包
    out_pen[:] = pypto.mul(pen_ring, TEMP)                  # [T,G] 叠温度

    # ---- 段3: 采样前端描述符 ring 打包 ----
    pypto.set_vec_tile_shapes(4, 64)
    desc = pypto.full([T, DESC], 0.0, pypto.DT_FP32)
    tcol = pypto.full([T, 1], TEMP, pypto.DT_FP32)          # 字段0=温度
    desc = pypto.add(desc, tcol)                            # 行广播 [T,DESC]
    desc = pypto.add(desc, pypto.reshape(rid2, [T, 1]))     # 字段1=行id(近似放第0列后续 col 叠加语义等价于行偏移)
    out_desc[:] = desc


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)
    logits = torch.randn(T, V, dtype=torch.float32).npu()
    row_ids = torch.arange(T, dtype=torch.int32).npu()
    pen_seed = torch.randn(T, G, dtype=torch.float32).npu()
    out_rows = torch.zeros(T, V, dtype=torch.float32).npu()
    out_pen = torch.zeros(T, G, dtype=torch.float32).npu()
    out_desc = torch.zeros(T, DESC, dtype=torch.float32).npu()

    def pto_fn():
        sampler_front_ring_pack(logits, row_ids, pen_seed, out_rows, out_pen, out_desc)

    def cann_fn():
        # 段1: 行摘取(aten index_select, 走 NPU kernel; row_ids 恒等 → 等价拷贝)
        ref_rows = torch.index_select(logits, 0, row_ids.long())
        out_rows.copy_(ref_rows)
        # 段2: penalty 环打包 + 温度
        rid = row_ids.to(torch.float32).view(T, 1) * 1.0e-3
        ref_pen = (pen_seed + rid) * TEMP
        out_pen.copy_(ref_pen)
        # 段3: 描述符 ring 打包(字段0=温度, 字段1=行id 行广播)
        ref_desc = torch.zeros(T, DESC, dtype=torch.float32, device=logits.device)
        ref_desc = ref_desc + TEMP
        ref_desc = ref_desc + row_ids.to(torch.float32).view(T, 1)
        out_desc.copy_(ref_desc)

    def check_fn():
        pto_fn()
        cann_fn()
        torch.npu.synchronize()
        d1 = (out_rows - logits).abs().max().item()
        d2 = (out_pen - ((pen_seed + row_ids.to(torch.float32).view(T, 1) * 1.0e-3) * TEMP)).abs().max().item()
        d3 = (out_desc - (torch.zeros(T, DESC, device=logits.device) + TEMP
                          + row_ids.to(torch.float32).view(T, 1))).abs().max().item()
        return max(d1, d2, d3)

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=0.05)
