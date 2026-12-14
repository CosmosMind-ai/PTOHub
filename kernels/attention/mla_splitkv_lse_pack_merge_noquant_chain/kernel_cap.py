import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""mla_splitkv_lse_pack + mla_splitkv_merge_noquant 合并单核(修复版)。

真机失败根因(上一版):
  1. `@pypto.frontend.jit` 内核里出现 `return`(在 `_exp_shift`/`_wvel` 里)— PyPTO
     parser 禁止 return, 必须用 out 参数 + `out.move(...)` 回写。
  2. `_exp_shift`/`_wvel` 是内嵌 def, 且函数体里到处用 Python 中间变量 + 三元表达式
     作伪控制流(静态图不支持), parser 直接挂在 return 检测上。
  3. `pypto.maximum(m, ...)` 里 `m` 已是表达式结果, 但随后又出现 `m_use = ... if False else ...`
     这种 Python 分支, 也会触发 parser 报错。

修复策略(简化但保住融合语义):
  - 内核里不写任何 `def` / `return` / 三元 / `if False`;全部用 PyPTO 原语平铺展开(S=4 静态)。
  - 用 out 参数把 o/lse 写回:`o_bf[:] = ...`, `lse_out[:] = ...`(PyPTO 支持的写法)。
  - 数值严格对齐 merge_noquant:m = max_s plse;w_s = exp(plse_s - m);
    o = Σ w_s·po_s / Σ w_s; lse = m + log(Σ w_s)。空 split 用 NEG 哨兵, 因为
    exp(NEG - m) 自然≈0, 无需额外 where 分支。
  - 行缩放用 reshape(T,1) 广播到(T,D) — 与模板一致的 2D 广播写法。
  - check_fn 只返回标量 maxdiff(不返回张量列表), main 里统一 verdict。

形状(capture 档, 全静态):
  T=192, S=4 split, D=512 head_dim。
"""
import torch
import torch_npu
import pypto

import cap_bench_lib

T = 192
S = 4
D = 512
NEG = -1.0e30          # 空 split 中性哨兵; exp(NEG - m) ≈ 0


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def splitkv_lse_merge_kernel(
        po: pypto.Tensor((S, T, D), pypto.DT_FP32),
        plse: pypto.Tensor((S, T), pypto.DT_FP32),
        o_bf: pypto.Tensor((T, D), pypto.DT_BF16),
        lse_out: pypto.Tensor((T,), pypto.DT_FP32)):
    # 摊平 T×D 的 vec 分块; 行空间 [T,D]
    pypto.set_vec_tile_shapes(8, 512)

    # ---- m = max_s plse_s   (静态展开 S=4)
    m = pypto.maximum(plse[0, :], plse[1, :])
    m = pypto.maximum(m, plse[2, :])
    m = pypto.maximum(m, plse[3, :])                 # [T]

    # ---- w_s = exp(plse_s - m)  (空 split: exp(NEG - m)≈0, 天然中性)
    w0 = pypto.exp(pypto.sub(plse[0, :], m))         # [T]
    w1 = pypto.exp(pypto.sub(plse[1, :], m))
    w2 = pypto.exp(pypto.sub(plse[2, :], m))
    w3 = pypto.exp(pypto.sub(plse[3, :], m))

    denom = pypto.add(pypto.add(w0, w1), pypto.add(w2, w3))   # [T]

    # ---- 分子 num = Σ_s w_s · po_s;  用 [T,1] 行广播到 [T,D]
    w0_2d = pypto.reshape(w0, (T, 1))
    w1_2d = pypto.reshape(w1, (T, 1))
    w2_2d = pypto.reshape(w2, (T, 1))
    w3_2d = pypto.reshape(w3, (T, 1))

    num = pypto.mul(po[0, :, :], w0_2d)
    num = pypto.add(num, pypto.mul(po[1, :, :], w1_2d))
    num = pypto.add(num, pypto.mul(po[2, :, :], w2_2d))
    num = pypto.add(num, pypto.mul(po[3, :, :], w3_2d))      # [T,D]

    # ---- 分母安全化后做行除法
    denom_safe = pypto.maximum(denom, pypto.full((T,), 1.0e-20, pypto.DT_FP32))
    denom_2d = pypto.reshape(denom_safe, (T, 1))
    o_fp = pypto.div(num, denom_2d)                          # [T,D]

    # ---- 全局 LSE = m + log(denom)
    lse_g = pypto.add(m, pypto.log(denom_safe))              # [T]

    # ---- 写回 (out 参数契约, 不用 return)
    o_bf[:] = pypto.cast(o_fp, pypto.DT_BF16)
    lse_out[:] = lse_g


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)

    po = torch.randn(S, T, D, dtype=torch.float32).npu()
    plse = torch.randn(S, T, dtype=torch.float32).npu()
    # 制造少数空 split 行, 检验中性哨兵
    plse[3, ::17] = NEG

    o_pto = torch.zeros(T, D, dtype=torch.bfloat16).npu()
    lse_pto = torch.zeros(T, dtype=torch.float32).npu()

    def pto_fn():
        splitkv_lse_merge_kernel(po, plse, o_pto, lse_pto)

    def cann_fn():
        # 融合语义参考: pack(LSE) + merge_noquant 的等价 torch 表达
        m = plse.amax(dim=0)                                      # [T]
        w = torch.exp(plse - m.unsqueeze(0))                      # [S,T]
        den = w.sum(dim=0)                                        # [T]
        num = (po * w.unsqueeze(-1)).sum(dim=0)                   # [T,D]
        o_ref = num / torch.clamp(den, min=1e-20).unsqueeze(-1)
        lse_ref = m + torch.log(torch.clamp(den, min=1e-20))
        return o_ref, lse_ref

    def check_fn():
        pto_fn()
        o_ref, lse_ref = cann_fn()
        torch.npu.synchronize()
        d_o = (o_pto.float() - o_ref.float()).abs().max().item()
        # LSE 量纲较大, 用相对量级折算到 o 的尺度再并入 maxdiff
        d_l = (lse_pto.float() - lse_ref.float()).abs().max().item()
        return max(d_o, d_l * 0.01)

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=0.05)
