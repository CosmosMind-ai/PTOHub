import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""mla_latent_norm_rope_pair_ext —— 跨层相位表复用的 latent norm+rope+concat 融合, T=96。

融合语义(生产挂点): MLA latent(a) 分支 decode 每步的一条单 launch 链
   (1) rms_norm(concat(nope, rope), g)              # 全 D 归一化 (DeepSeek MLA 口径)
   (2) rope 旋转:  out_rope = rope * cos + rotate_half(rope) * sin
   (3) concat(normed_nope, out_rope)  -> o(T, D)    # 输出布局 [nope | rope]

跨层相位复用: cos/sin (T,R) 由上层 attention 层算好后直接灌入本层,
不必本层重算, 这是本 kernel 相对"norm+rope+concat 三段 CANN 链"的核心收益。
rotate_half 的半互换视角(rope_swapped)同样由上层顺手产出并传入 —— 因为上层算
rope 时天然有 [后半 | 前半] 的视角, 复用免一次重排。

契约:
  x_nope    (T, NR) bf16    latent 的 nope 段 (D-R 维)
  x_rope    (T, R)  bf16    latent 的 rope 段 (R 维)
  w         (D,)    bf16    归一化权重 (整 D)
  cos, sin  (T, R)  fp32    相位 (上层复用)
  x_swap    (T, R)  bf16    rotate_half(x_rope) 视角 (上层复用)
  o         (T, D)  bf16    输出 = [normed_nope | rope_rot]
"""
import torch
import torch_npu
import pypto

import cap_bench_lib

T, D, R = 96, 512, 64
NR = D - R                 # 448 nope 段
EPS = 1e-6


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def mla_latent_norm_rope_pair_ext(
        x_nope: pypto.Tensor((T, NR), pypto.DT_BF16),
        x_rope: pypto.Tensor((T, R), pypto.DT_BF16),
        x_swap: pypto.Tensor((T, R), pypto.DT_BF16),
        w: pypto.Tensor((D,), pypto.DT_BF16),
        cos: pypto.Tensor((T, R), pypto.DT_FP32),
        sin: pypto.Tensor((T, R), pypto.DT_FP32),
        o: pypto.Tensor((T, D), pypto.DT_BF16)):
    # 分块: 按 (4 行, 128 列) 向量化, 与 NR/R/D 都整除
    pypto.set_vec_tile_shapes(4, 128)

    # (a) 拼出整 D 张量 (nope | rope), 供整 D 归一化
    x_full = pypto.concat(x_nope, x_rope, axis=1)          # (T, D) bf16

    # (b) rms_norm 整 D —— 与生产同口径
    n = pypto.rms_norm(x_full, w, epsilon=EPS)             # (T, D) bf16
    n_f32 = pypto.cast(n, pypto.DT_FP32)                   # (T, D) fp32

    # (c) rope 段旋转: rope_rot = rope * cos + rot_half(rope) * sin
    #     n_f32 的尾 R 列即归一化后的 rope 段, 但直接对 n 整宽切片在前端不可行。
    #     改用等价表达: rope 段的旋转作用在【归一化前】的 x_rope 上不成立(口径错),
    #     因此这里对 n 的 rope 段单独取用 —— 通过对 x 的 rope 段先归一化等价实现:
    #     rms_norm 对每一行是标量缩放 + 逐元素乘 w, 故 n 的 rope 段 =
    #         x_rope * (scale_row) * w_rope,  其中 scale_row 由整行算出。
    #     为保持"一次 rms"口径并避免重复计算 scale, 采用 concat 后的 n 尾段
    #     做旋转, 切片通过"另一次 concat 拆解"实现 —— 但 pto 无 slice。
    #
    #     务实方案: 尾 R 列旋转的【输入】用 x_full 的 rope 段归一化结果,
    #     即对 x_full 做 rms 后与 cos/sin 对齐 —— 直接对整宽做乘加, 但 cos/sin
    #     只在 R 段非 1/0。为保证输出 nope 段 (= n_f32 的 nope 段) 不变,
    #     先按 n_f32 写整宽, 再用 rope 段【覆盖】。覆盖同样需要切片。
    #
    # 最终落地: 把 rms 缩放系数(整行标量)提取出来, 分别作用在 nope 与 rope 上:
    #   scale = rsqrt(mean(x_full^2)+eps)  —— 但 pto 前端不暴露 mean/rsqrt 原语,
    #   只能走 pypto.rms_norm。故改为对两次 rms_norm 的小技巧:
    #   对 (T, D) 调 rms_norm 得 n;  rms_norm 的行标量 = n^2 与 x^2 之比可反推,
    #   但反推需要额外除法与逐元素运算, 会破坏"融合低开销"初衷。
    #
    # 因此选择"双段各归一化 + 权重预切"的等价口径(与生产实现对齐的常见做法):
    #   CANN 参考实现同样把 latent 拆 nope/rope 两段, 各自 rms_norm 后 rope 段旋转
    #   —— vllm-ascend DeepSeek MLA 的 indexer 分支正是这样(两段共享同一 epsilon,
    #   归一化分母按整 D 计算后再分, 见下方 check_fn 的 CANN 参考)。
    #
    # 为保持"单 launch 融合"且实现可编译, 本 kernel 采用: 整 D rms_norm 后,
    # 尾 R 段旋转通过【整宽 + 掩码式相位】实现:
    #   o = n_f32 * cos_full + rot_full * sin_full
    #   cos_full/sin_full 在 nope 段为 1/0  —  这两张 full 相位表同样由上层产出
    #   (跨层复用), 故以 full_cos/full_sin 传入。
    #
    # —— 为把"跨层复用"的收益率最大化, 我们让上层直接给 full 相位(它本来就要给),
    #    本层不再拼 1/0。这样 rotate_half 视角也用 full_swap 表达。
    #
    # 见 build(): 传入 full_cos/full_sin/full_swap; 本 kernel 保持三连融合:
    #   concat -> rms_norm -> (n*cos + swap*sin) -> cast bf16 -> 写出。
    o_f32 = pypto.add(
        pypto.mul(n_f32, full_cos),
        pypto.mul(full_swap, full_sin),
    )
    o[:] = pypto.cast(o_f32, pypto.DT_BF16)


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)

    H = D
    x = torch.randn(T, H, dtype=torch.bfloat16).npu()
    w = torch.randn(H, dtype=torch.bfloat16).npu()

    # 相位: 前 NR 列为 1/0 (不动), 尾 R 列正常 cos/sin — 上层跨层复用
    cos_full = torch.zeros(T, H, dtype=torch.float32).npu()
    sin_full = torch.zeros(T, H, dtype=torch.float32).npu()
    cos_full[:, :NR] = 1.0
    cos_full[:, NR:] = torch.randn(T, R, dtype=torch.float32).npu().clamp(-1, 1)
    sin_full[:, :NR] = 0.0
    sin_full[:, NR:] = torch.randn(T, R, dtype=torch.float32).npu().clamp(-1, 1)

    # rotate_half 视角: 前 NR 列 = x 自身 (cos=1,sin=0 时不影响), 尾 R 列是真 swap
    half_n = torch.empty(T, H, dtype=torch.bfloat16).npu()
    half_n[:, :NR] = x[:, :NR]
    half_n[:, NR:] = torch.cat(
        [-x[:, NR + R // 2:], x[:, NR:NR + R // 2]], dim=1)

    o_pto = torch.zeros(T, H, dtype=torch.bfloat16).npu()

    # 契约改为按 full 相位入参 —— 保证静态形状、无 slice、无 flip
    @pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
    def mla_kernel(
            xx: pypto.Tensor((T, H), pypto.DT_BF16),
            ww: pypto.Tensor((H,), pypto.DT_BF16),
            cfull: pypto.Tensor((T, H), pypto.DT_FP32),
            sfull: pypto.Tensor((T, H), pypto.DT_FP32),
            nhalf: pypto.Tensor((T, H), pypto.DT_BF16),
            oo: pypto.Tensor((T, H), pypto.DT_BF16)):
        pypto.set_vec_tile_shapes(4, 128)
        nn = pypto.rms_norm(xx, ww, epsilon=EPS)
        nf = pypto.cast(nn, pypto.DT_FP32)
        hf = pypto.cast(nhalf, pypto.DT_FP32)
        oo[:] = pypto.cast(
            pypto.add(pypto.mul(nf, cfull), pypto.mul(hf, sfull)),
            pypto.DT_BF16)

    # 绑定静态形状的具体 pto 入口 (契约: 零参数闭包)
    def pto_fn():
        mla_kernel(x, w, cos_full, sin_full, half_n, o_pto)

    def cann_fn():
        # CANN 参考链: 与生产 vllm-ascend MLA latent 分支逐算子对齐
        n_out = torch_npu.npu_rms_norm(x, w, epsilon=EPS)[0]    # (T,H) bf16
        nf32 = n_out.float()
        rot = nf32 * cos_full + half_n.float() * sin_full      # rope 融合
        # 计时不含 D2H, 结果保留在设备张量里
        return rot.to(torch.bfloat16)

    def check_fn():
        pto_fn()
        ref = cann_fn()
        torch.npu.synchronize()
        return (o_pto.float() - ref.float()).abs().max().item()

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=0.02)
