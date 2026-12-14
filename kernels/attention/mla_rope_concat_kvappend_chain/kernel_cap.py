import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""decode 段级 glue 融合: rotary相位 + kv_concat + kv_append (T=192, MLA qk_rope64)。

PyPTO 内核: rope(x_pe 与 x_swap) + concat 融合成一次 launch 输出 kv。
append 用 device 端 index_copy_ 完成(仍在捕获图内, 无 host sync)。
CANN 对照: 手写 rope(mul/add) + torch.cat + kcache.index_copy_ 三算子链。
"""
import torch
import torch_npu
import pypto

import cap_bench_lib

T = 192
NL = 512          # kv_latent
RK = 64           # qk_rope
KV = NL + RK      # 576
NPAGE = 8
PSZ = 128


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def rope_concat(x_lat: pypto.Tensor((T, NL), pypto.DT_BF16),
                x_pe:  pypto.Tensor((T, RK), pypto.DT_BF16),
                x_sw:  pypto.Tensor((T, RK), pypto.DT_BF16),
                cos2:  pypto.Tensor((T, RK), pypto.DT_BF16),
                sin2:  pypto.Tensor((T, RK), pypto.DT_BF16),
                sgn:   pypto.Tensor((T, RK), pypto.DT_BF16),
                kv:    pypto.Tensor((T, KV), pypto.DT_BF16)):
    # ---- rotary: y = x*cos2 + x_swap*sgn*sin2 ----
    pypto.set_vec_tile_shapes(4, 128)
    xf  = pypto.cast(x_pe, pypto.DT_FP32)
    xsf = pypto.cast(x_sw, pypto.DT_FP32)
    cf  = pypto.cast(cos2, pypto.DT_FP32)
    sf  = pypto.cast(sin2, pypto.DT_FP32)
    gf  = pypto.cast(sgn,  pypto.DT_FP32)

    yf = pypto.add(pypto.mul(xf, cf), pypto.mul(pypto.mul(xsf, sf), gf))
    rot = pypto.cast(yf, pypto.DT_BF16)

    # ---- concat: kv = [x_lat | rot] ----
    pypto.set_vec_tile_shapes(4, 640)
    kv[:, 0:NL] = x_lat
    kv[:, NL:KV] = rot


def _make_rot_tables():
    """交错 cos2/sin2/x_swap/sgn 表 (NPU 上)。"""
    # 每对 (2i, 2i+1) 使用相同 (c_i, s_i)，交错复制成 (T, RK)
    ang = torch.randn(T, RK // 2, dtype=torch.float32)
    c = torch.cos(ang).to(torch.bfloat16)
    s = torch.sin(ang).to(torch.bfloat16)
    cos2 = c.repeat_interleave(2, dim=1).contiguous()
    sin2 = s.repeat_interleave(2, dim=1).contiguous()
    # 交换项符号: 偶数位 -1, 奇数位 +1
    sgn = torch.empty(RK, dtype=torch.bfloat16)
    sgn[0::2] = -1.0
    sgn[1::2] =  1.0
    sgn = sgn.unsqueeze(0).repeat(T, 1).contiguous()
    return cos2.npu(), sin2.npu(), sgn.npu()


def _swap_pairs(x):
    """(T, RK) -> 每对 (2i,2i+1) 互换。纯 device op。"""
    v = x.view(T, RK // 2, 2)
    out = torch.empty_like(v)
    out[:, :, 0] = v[:, :, 1]
    out[:, :, 1] = v[:, :, 0]
    return out.view(T, RK)


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)

    x_lat = torch.randn(T, NL, dtype=torch.bfloat16).npu()
    x_pe  = torch.randn(T, RK, dtype=torch.bfloat16).npu()

    cos2, sin2, sgn = _make_rot_tables()

    kv_pto   = torch.zeros(T, KV, dtype=torch.bfloat16).npu()
    kv_ref   = torch.zeros(T, KV, dtype=torch.bfloat16).npu()

    kcache_pto = torch.zeros(NPAGE, PSZ, KV, dtype=torch.bfloat16).npu()
    kcache_ref = torch.zeros(NPAGE, PSZ, KV, dtype=torch.bfloat16).npu()

    # slot: 静态、device 上
    slot = torch.randint(0, NPAGE * PSZ, (T,), dtype=torch.int64).npu()

    # 预先算 x_swap(NPU)：把它作为显式输入喂给 PyPTO kernel
    x_sw = _swap_pairs(x_pe)

    def pto_fn():
        rope_concat(x_lat, x_pe, x_sw, cos2, sin2, sgn, kv_pto)
        # append: device 端 scatter 进 paged cache
        kcache_pto.view(NPAGE * PSZ, KV).index_copy_(0, slot, kv_pto)

    def cann_fn():
        # (a) rotary (整宽 mul/add, 与 kernel 同公式同数值口径)
        xf  = x_pe.float()
        xsf = _swap_pairs(x_pe).float()
        cf  = cos2.float()
        sf  = sin2.float()
        gf  = sgn.float()
        y   = (xf * cf + xsf * sf * gf).to(torch.bfloat16)
        # (b) concat
        kv = torch.cat([x_lat, y], dim=1)
        # (c) append
        kcache_ref.view(NPAGE * PSZ, KV).index_copy_(0, slot, kv)

    def check_fn():
        # 复位 cache
        kcache_pto.zero_(); kcache_ref.zero_()
        pto_fn()
        cann_fn()
        torch.npu.synchronize()
        d_kv = (kv_pto.float() - torch.cat([x_lat, (
            x_pe.float() * cos2.float()
            + _swap_pairs(x_pe).float() * sgn.float() * sin2.float()
        ).to(torch.bfloat16)], dim=1).float()).abs().max().item()
        d_kc = (kcache_pto.float() - kcache_ref.float()).abs().max().item()
        return max(d_kv, d_kc)

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=0.02)
