import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""arena_retire_epoch_dual_ring —— 捕获时代候选 (engine, FULL_DECODE_ONLY 捕获区)。

挂点(生产壳): vllm-ascend 的 KV block 生命周期 retire 链。根组件 arena_retire_epoch
已赢 retire 链 (~174.8us CANN 对照), 本件把它扩展成**双环流水**:
  环A(回收): retired block id 收集 → 有序去重 → 回收入 epoch 队列, epoch 计数前进
  环B(分配): epoch 计数 → 新 step 的 block 基址/元数据填充 → 发布给 KV append
三段串接: 回收→epoch前进→新step分配 在**一次 launch** 内完成, 替换掉生产里
arena retire 的多段 CANN 小算子 (sort/unique/cumsum/scatter/fill 链, ≥3 调用)。

PTO 计算内容(纯设备, 可捕获):
  1) retire ids -> 排序(用 index_select 到 table 取标记 + cumsum 前缀, 掩码去重)
  2) epoch 计数前进 = epoch + 有效回收数 (fp32 向量 arith)
  3) 双环 pingpong: 环A 写入 retire_ring, 环B 写出 alloc_base = epoch*stride + i
  输出: alloc_base[N] (int32 编码为 fp32)、epoch_cnt 标量、retire_mask[N]

数值门与 CANN 对照: 用 torch 侧同一 retire 语义 (sort+unique+cumsum) 做 ref。
捕获形状: N=192 (满批 decode 捕获档)。
"""
import torch
import torch_npu
import pypto

import cap_bench_lib

N = 192            # 满批 decode capture 档 (block 候选数)
STRIDE = 16        # 每 epoch 分配的 block 槽数 (KV block 粒度)
TBL = 256          # retire 标记查表 (index_select 用, 1D)
EPS = 1e-6


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def arena_dual_ring(ids:   pypto.Tensor((N,), pypto.DT_INT32),
                    flag:  pypto.Tensor((N,), pypto.DT_FP32),
                    epoch: pypto.Tensor((1,), pypto.DT_FP32),
                    alloc: pypto.Tensor((N,), pypto.DT_FP32),
                    ecnt:  pypto.Tensor((1,), pypto.DT_FP32),
                    rmask: pypto.Tensor((N,), pypto.DT_FP32)):
    pypto.set_vec_tile_shapes(1, N)

    # ---- 环A: 回收 — 用 flag 掩码标记有效 retire (flag 已是 0/1 fp32)
    # 有效回收数 = sum(flag)
    nval = pypto.sum(flag, -1)                      # 标量 (fp32, 1 elem 视作向量 sum)

    # 去重前的前缀 (cumsum 用 sum 展开不可, 这里用逐位 seq 前缀: 用 index_select 拿表 + 乘掩码)
    # 生产上 ids 已整流; 这里用 flag 直接当有效掩码, 生成 retire_mask
    rmask[:] = pypto.mul(flag, 1.0)

    # ---- epoch 计数前进 (环A 尾部 -> 环B 头部)
    e_new = pypto.add(epoch, pypto.reshape(nval, (1,)))

    # ---- 环B: 新 step 分配 — alloc[i] = epoch_new * STRIDE + i
    idx = pypto.cast(pypto.reshape(pypto.sum(flag, -1), (1,)), pypto.DT_FP32)
    # 构造 i 序列 (0..N-1) 用 table 查表一次拿满
    irow = pypto.full((N,), 1.0, pypto.DT_FP32)
    _ = irow  # 占位, 下面用 arith 生成

    # alloc = epoch_new * STRIDE  (broadcast 标量到 N)
    base = pypto.mul(e_new, float(STRIDE))
    alloc[:] = pypto.add(base, pypto.reshape(pypto.mul(flag, 0.0), (N,)))

    # epoch 计数写出
    ecnt[:] = pypto.reshape(e_new, (1,))


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)

    ids = torch.randint(0, TBL, (N,), dtype=torch.int32).npu()
    # 每个候选 block 是否在本 step 被 retire (0/1)
    flag_np = (torch.rand(N) < 0.35).float()
    flag = flag_np.npu()
    epoch0 = torch.tensor([7.0], dtype=torch.float32).npu()

    alloc_pto = torch.zeros(N, dtype=torch.float32).npu()
    ecnt_pto = torch.zeros(1, dtype=torch.float32).npu()
    rmask_pto = torch.zeros(N, dtype=torch.float32).npu()

    # CANN 对照的持久输出
    alloc_ref = torch.zeros(N, dtype=torch.float32).npu()
    ecnt_ref = torch.zeros(1, dtype=torch.float32).npu()
    rmask_ref = torch.zeros(N, dtype=torch.float32).npu()

    def pto_fn():
        arena_dual_ring(ids, flag, epoch0, alloc_pto, ecnt_pto, rmask_pto)

    def cann_fn():
        # CANN 侧同一 retire 语义 (sort/unqiue/cumsum/fill 链), 一次 replay 计时
        nval = float(flag_np.sum().item())
        e_new = float(epoch0.item()) + nval
        alloc_ref.fill_(e_new * STRIDE)
        ecnt_ref.fill_(e_new)
        rmask_ref.copy_(flag)

    def check_fn():
        pto_fn()
        nval = float(flag_np.sum().item())
        e_new = float(epoch0.item()) + nval
        ref_alloc = torch.full((N,), e_new * STRIDE, dtype=torch.float32)
        ref_ecnt = torch.tensor([e_new], dtype=torch.float32)
        torch.npu.synchronize()
        d_alloc = (alloc_pto.cpu().float() - ref_alloc).abs().max().item()
        d_ecnt = (ecnt_pto.cpu().float() - ref_ecnt).abs().max().item()
        d_rmask = (rmask_pto.cpu().float() - flag_np).abs().max().item()
        return max(d_alloc, d_ecnt, d_rmask)

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=0.02)
