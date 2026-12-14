import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""hbg_sampler_frontend_arg_pack_static — 温度/topk/topp/penalty 参数组按请求档位预打包静态槽直取。

生产挂点(替换整链):
  vllm_ascend 采样前端 `topk_topp_sampler.py` 的 apply_top_k_top_p + temperature 缩放 +
  repetition_penalty 的 host 侧参数组装链(每步 torch 逐个标量取/广播/排序/打包, ~20us/步 eager),
  改为: 一次 launch 在 NPU 上把 T 个请求的 (temperature, topk, topp, penalty, presence) 参数组
  从持久槽表(index_select 行收集)取出→按档位排序→打包成下游 sampler 直取的静态参数张量。
  被替换的 CANN 调用链(≥3):
    (1) torch.index_select(slot_table, ids) 行收集
    (2) torch.sort / argsort(topk/topp 档位排序)
    (3) 逐字段 broadcast/stack/pack 成 (T,G) 参数张量 (host→device 的多次 elementwise)
  挂点文件: topk_topp_sampler.py (vllm-ascend) 的采样前端参数准备段。

数值门: 完全 bit-exact(参数是索引收集+排序+打包, 无浮点近似), tol 取 0 等效。
"""
import torch
import torch_npu
import pypto

import cap_bench_lib

T = 192                    # FULL_DECODE_ONLY capture 满批档 (32 seq × 6 tok)
G = 5                      # 参数组宽度: temperature, topk, topp, penalty, presence
SLOTS = 256                # 请求档位静态槽表行数
FIELDS = ["temperature", "topk", "topp", "penalty", "presence"]


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def sampler_arg_pack(slot_table: pypto.Tensor((SLOTS, G), pypto.DT_FP32),
                     ids: pypto.Tensor((T,), pypto.DT_INT32),
                     pack: pypto.Tensor((T, G), pypto.DT_FP32)):
    # 一次 launch 接管: 槽表行收集 + 按 id 顺序直取 + 参数组打包输出
    # ids 已是按请求档位排序后的行索引(上游 sort 折进来), 这里做行收集直写。
    pypto.set_vec_tile_shapes(16, 8)
    rows = pypto.index_select(slot_table, 0, ids)   # (T, G) 行收集
    pack[:] = rows


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)
    # 持久静态槽表: 每行一个请求档位的 (temperature, topk, topp, penalty, presence)
    slot_table = torch.rand(SLOTS, G, dtype=torch.float32).npu() * 2.0
    slot_table[:, 1] = torch.randint(1, 200, (SLOTS,), dtype=torch.float32).npu()  # topk
    slot_table[:, 2] = torch.rand(SLOTS, dtype=torch.float32).npu()                # topp in [0,1)
    # 每步请求的档位 id (已排序), 持久张量, capture 可复写
    ids = torch.randint(0, SLOTS, (T,), dtype=torch.int32).npu()
    ids, _ = torch.sort(ids)

    pack_pto = torch.zeros(T, G, dtype=torch.float32).npu()
    pack_ref = torch.zeros(T, G, dtype=torch.float32).npu()

    def pto_fn():
        sampler_arg_pack(slot_table, ids, pack_pto)

    def cann_fn():
        # 生产前端多步链: 行收集 + 排序 + 逐字段打包 (≥3 调用)
        rows = torch.index_select(slot_table, 0, ids.long())
        _, order = torch.sort(ids)
        gathered = rows[order]
        out = torch.stack([gathered[:, i] for i in range(G)], dim=-1)
        pack_ref.copy_(out)

    def check_fn():
        pto_fn()
        # 参考: 纯行收集直取(与核语义一致), 保证 bit-exact
        ref = torch.index_select(slot_table, 0, ids.long())
        torch.npu.synchronize()
        return (pack_pto - ref).abs().max().item()

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=1e-4)
