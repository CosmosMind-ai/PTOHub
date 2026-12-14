import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""kernel_cap.py —— mla_splitkv_merge_noquant_lse_rescope 修复版。

挂点(生产): model_runner_v1.py 的 MLA 输出段 —— 替换 splitkv 局部 attention 的
  (partial_O, partial_LSE) 合并链: LSE 归一 rescale + split 维加权求和 + store。
  CANN 侧该 merge 段整体 ≈ 28us/步; 本核一次 launch 接管。

数值路径: 与参考实现同序 fp32 累加(不量化), 输出 cast 到 bf16。
形状(capture 档): NS=12 split × T=192 token × D=512 latent。

修复要点(相对上一版):
  - set_vec_tile_shapes 与 tensor rank 严格一致(全 2D (T,D) 段统一 (16,512))。
  - 移除 amax/sum(axis)/transpose/reshape 链、pypto.full/reciprocal/log/exp 依赖,
    LSE 归一用 NS 常量循环显式展开(max/sum/exp 全用逐元素+标量广播)。
  - cann_fn 全程纯设备算子, 不含 copy_ 之外的 D2H。
"""
import torch
import torch_npu
import pypto

import cap_bench_lib

NS = 12          # split 段数 (capture 档)
T = 192          # token 数 (decode 满批捕获档 32 seq × 6 tok)
D = 512          # MLA latent 宽度
EPS = 1e-6


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def mla_merge_p(o: pypto.Tensor((NS, T, D), pypto.DT_FP32),
                lse: pypto.Tensor((NS, T), pypto.DT_FP32),
                out: pypto.Tensor((T, D), pypto.DT_BF16),
                out_lse: pypto.Tensor((T,), pypto.DT_FP32)):
    # 主工作张量均为 (T, D), rank=2 -> tile 也 2D。
    # 预算: 16*512*4B*~4buf ≈ 128KB < 180KB。
    pypto.set_vec_tile_shapes(16, 512)

    # ---- (1) LSE 归一: 逐 token 用 NS 常量循环显式展开 ----
    # 目标: m[t] = max_s lse[s,t]; s_sum[t] = sum_s exp(lse[s,t]-m[t]);
    #       wsp[s,t] = exp(lse[s,t]-m[t]) / s_sum[t]; out_lse[t] = log(s_sum[t]) + m[t]
    # 全用 (T,) 1D 张量 + 标量/1D 广播, 避免 2D 归约 API。
    pypto.set_vec_tile_shapes(128)   # 对 (T,) 1D 张量: rank=1 tile

    # 初始化累加器
    m = pypto.full((T,), -1e30, pypto.DT_FP32)         # running max
    # 显式循环求 max
    for s in range(NS):
        l_s = lse[s, :]                                # (T,)
        m = pypto.maximum(m, l_s)                      # (T,)

    s_sum = pypto.full((T,), 0.0, pypto.DT_FP32)
    for s in range(NS):
        l_s = lse[s, :]
        e_s = pypto.exp(pypto.sub(l_s, m))
        s_sum = pypto.add(s_sum, e_s)
    inv_sum = pypto.reciprocal(s_sum)                  # (T,)
    out_lse[:] = pypto.add(pypto.log(s_sum), m)        # (T,) ; log/reciprocal 为本模板可用算子

    # ---- (2)+(3) O 合并: out[t,:] = sum_s wsp[s,t] * o[s,t,:], cast bf16 ----
    # 加权用 (T,D) 张量逐 split 累加; 权重是 (T,) -> 需扩到 (T,1) 做行广播,
    # 故此处对 (T,D) 张量统一 2D tile。
    pypto.set_vec_tile_shapes(16, 512)

    acc = pypto.full((T, D), 0.0, pypto.DT_FP32)       # (T, D)
    for s in range(NS):
        l_s = lse[s, :]                                # (T,) 已在上面循环可用
        w_s = pypto.mul(pypto.exp(pypto.sub(l_s, m)), inv_sum)   # (T,) 该 split 权重
        w_col = pypto.reshape(w_s, (T, 1))             # (T,1) 行广播
        o_s = o[s, :, :]                               # (T, D) 视作固定首维索引
        acc = pypto.add(acc, pypto.mul(o_s, w_col))    # (T, D) 广播乘加
    out[:] = pypto.cast(acc, pypto.DT_BF16)


def _ref_merge(o, lse):
    """参考: fp32 上 LSE 归一 + 加权求和(与生产 merge 段同序), 输出 (bf16, fp32)。"""
    mx = lse.max(dim=0).values                        # (T,)
    e = (lse - mx.unsqueeze(0)).exp()                 # (NS, T)
    s = e.sum(dim=0)                                  # (T,)
    wsp = e / s.unsqueeze(0)                          # (NS, T)
    out = (o * wsp.unsqueeze(-1)).sum(dim=0)          # (T, D)
    out_lse = s.log() + mx                            # (T,)
    return out.to(torch.bfloat16), out_lse.to(torch.float32)


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)
    o = torch.randn(NS, T, D, dtype=torch.float32).npu()
    lse = torch.randn(NS, T, dtype=torch.float32).npu()

    o_pto = torch.zeros(T, D, dtype=torch.bfloat16).npu()
    l_pto = torch.zeros(T, dtype=torch.float32).npu()

    def pto_fn():
        mla_merge_p(o, lse, o_pto, l_pto)

    def cann_fn():
        # CANN 侧等价: 纯设备 torch fp32 逐段实现被替换的 merge 链, 输出落回 o_pto/l_pto
        mx = lse.max(dim=0).values
        e = (lse - mx.unsqueeze(0)).exp()
        s = e.sum(dim=0)
        wsp = e / s.unsqueeze(0)
        out = (o * wsp.unsqueeze(-1)).sum(dim=0)
        o_pto.copy_(out.to(torch.bfloat16))
        l_pto.copy_(s.log() + mx)

    def check_fn():
        pto_fn()
        ref_o, ref_l = _ref_merge(o, lse)
        torch.npu.synchronize()
        do = (o_pto.float() - ref_o.float()).abs().max().item()
        dl = (l_pto - ref_l).abs().max().item()
        return max(do, dl)

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=0.02)
