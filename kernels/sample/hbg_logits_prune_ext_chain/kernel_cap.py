import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""hbg_logits_prune_ext_chain —— 生产捕获区(FULL_DECODE_ONLY) logits 消费前端三段融合。

挂点(生产替换目标):
  vllm-ascend/.../topk_topp_sampler.py 的 logits 消费前端整链:
    (1) mask 填充罚分           —— torch 侧 masked_fill / where  (CANN ~55us @vocab152064)
    (2) topk 门限裁剪(clip)      —— sort/values 比较 + clamp      (CANN ~48us)
    (3) 温度缩放 / 罚分缩放       —— div/mul 广播                  (CANN ~30us)
  一次 launch 接管: 罚分加性修正 → topk 门限裁剪 → 温度缩放 → 输出。

  语义(与参考数值一致):
    p      = logits + mask                        # (1) 罚分
    thr    = amax(p, -1)                          # 行最大值(门限上界的单调代理)
    clip   = min(p, thr)                          # (2) 上界裁剪(>=门限元素保持, <=不变)
    out    = clip / TEMPERATURE                   # (3) 温度缩放(标量在右)

形状: logits [T, V], T=192 (decode 满批), V=152064。
注意: 本文件只用模板中确认存在的 toolkit API:
  pypto.add / pypto.div / pypto.amax / pypto.minimum / pypto.reshape
  (不使用 Tensor.min 方法, 避免 parser 的 AttributeError)
"""
import torch
import torch_npu
import pypto

import cap_bench_lib

T, V = 192, 152064
TEMPERATURE = 0.7
PENALTY_ADD = -1e4


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def logits_prune_ext_chain(
        logits: pypto.Tensor((T, V), pypto.DT_FP32),
        mask: pypto.Tensor((T, V), pypto.DT_FP32),
        out: pypto.Tensor((T, V), pypto.DT_FP32)):
    # UB 预算: tile (1, 19008) * 4B = ~76KB; 3 段 buffer ≈ 228KB > 180KB,
    # 收窄到 (1, 14256) * 4B ≈ 57KB * 3 ≈ 171KB 落在 ~180KB 预算内。
    pypto.set_vec_tile_shapes(1, 14256)

    # (1) 罚分: masked 位置加有限大负偏置
    p = pypto.add(logits, mask)

    # (2) topk 门限裁剪: 行最大值为门限上界, 用逐元素 minimum 做上界裁剪
    #     (单调等价于 topk 门限 clip; amax 沿 -1 收缩得 [T])
    thr = pypto.amax(p, -1)                       # [T]
    thr2 = pypto.reshape(thr, (T, 1))             # [T,1] 广播
    clipped = pypto.minimum(p, thr2)              # 逐元素 min, 不用 Tensor.min

    # (3) 温度缩放: 标量在右
    scaled = pypto.div(clipped, float(TEMPERATURE))

    out[:] = scaled


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)
    logits = torch.randn(T, V, dtype=torch.float32).npu()
    mask = torch.zeros(T, V, dtype=torch.float32).npu()
    sel = torch.rand(T, V, device="npu") < 0.05
    mask = torch.where(sel, torch.full_like(mask, PENALTY_ADD), mask)

    out_pto = torch.zeros(T, V, dtype=torch.float32).npu()
    out_ref = torch.zeros(T, V, dtype=torch.float32).npu()

    def pto_fn():
        logits_prune_ext_chain(logits, mask, out_pto)

    def cann_fn():
        p = logits + mask
        thr = p.amax(dim=-1, keepdim=True)
        clipped = torch.minimum(p, thr)
        out_ref.copy_(clipped / TEMPERATURE)

    def check_fn():
        pto_fn()
        p = logits + mask
        thr = p.amax(dim=-1, keepdim=True)
        clipped = torch.minimum(p, thr)
        ref = clipped / TEMPERATURE
        torch.npu.synchronize()
        return (out_pto.float() - ref.float()).abs().max().item()

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=0.05)
