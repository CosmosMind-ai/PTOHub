import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""decode_backlog_worker_steer：为尚未生成 KV 的新请求选择 (worker, replay 档)。

运行：STEER_WORKERS=4 STEER_T=96 python kernel_cap.py
分别测 2/4 worker × 24/96/192；每进程只编译、捕获一个静态形状。
T 是该配置的静态请求描述符容量，不是等待凑批的阈值；空行标为 ineligible。
每个配置都比较三种目标档位，列按 (24, 96, 192) 排列，档内按 worker ID 排列。

PTO 输出 one-hot 提案；全零表示没有可用目标。提案不扣 credit、不分配 KV。
生产接线使用 ingress ring 的可用 credit 和目标 worker 已驻留图的可预留
replay 行数。所有档共享的物理额度不能按档重复承诺。唯一提交方按请求顺序
复核请求代次、无 KV 且未绑定状态、快照 epoch 和两种额度，再在同一事务中
扣减共享额度并绑定 worker。提交失败走原 admission 路径；不迁移已有 KV
或已绑定的会话。档位余量必须是目标 replay epoch 的可承诺行数，不是
T 减去某次历史 replay 的实际占用。

选址必须在首个 KV 写入前完成，不能塞进该请求的首次 decode replay 再反向
决定归属。生产使用已有的 ingress 设备提交链路消费提案；本文件不实现
跨卡快照发布或设备提交器。若实际调度器只能在 host 消费结果，不应通过
捕获内 D2H 接入，也不能用本微基准声称生产已接通。

CAP_BENCH 比较同一策略的 PTO 与官方镜像 torch_npu/CANN 算子组合的纯设备
replay 时间，不代表官方 serving 调度器 A/B。上线另用相同到达轨迹、请求配置
和资源做 FULL_DECODE_ONLY A/B：从选址前的 admission 入口到首次 decode
replay 设备开始，比较 p95（目标下降 >=50 us），同时要求稳态 token/s
不降。快照发布、提案消费、争用重试和 fallback 均留在生产测量口径内。
"""

import os

import torch
import torch_npu
import pypto

import cap_bench_lib


WORKERS = int(os.environ.get("STEER_WORKERS", "4"))
T = int(os.environ.get("STEER_T", "96"))
BUCKETS = (24, 96, 192)
if WORKERS not in (2, 4) or T not in BUCKETS:
    raise ValueError("STEER_WORKERS must be 2/4; STEER_T must be 24/96/192")

ROUTES = len(BUCKETS) * WORKERS
LANES = 8 if WORKERS == 2 else 16
ROW_SHAPE = (T, 1)
LANE_SHAPE = (1, LANES)
OUTPUT_SHAPE = (T, LANES)
ETA_MAX = 65535
ETA_STRIDE = 16.0
DENY_PENALTY = 1048576.0


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def steer_p(
    dma_need: pypto.Tensor(ROW_SHAPE, pypto.DT_FP32),
    row_need: pypto.Tensor(ROW_SHAPE, pypto.DT_FP32),
    ineligible: pypto.Tensor(ROW_SHAPE, pypto.DT_FP32),
    dma_free: pypto.Tensor(LANE_SHAPE, pypto.DT_FP32),
    row_free: pypto.Tensor(LANE_SHAPE, pypto.DT_FP32),
    replay_eta: pypto.Tensor(LANE_SHAPE, pypto.DT_FP32),
    blocked: pypto.Tensor(LANE_SHAPE, pypto.DT_FP32),
    priority: pypto.Tensor(LANE_SHAPE, pypto.DT_FP32),
    output: pypto.Tensor(OUTPUT_SHAPE, pypto.DT_FP32),
):
    pypto.set_vec_tile_shapes(8, LANES)

    dma_gap = pypto.sub(dma_need, dma_free)
    row_gap = pypto.sub(row_need, row_free)
    dma_short = pypto.add(dma_gap, pypto.abs(dma_gap))
    row_short = pypto.add(row_gap, pypto.abs(row_gap))
    shortfall = pypto.mul(pypto.add(dma_short, row_short), 0.5)
    denied = pypto.add(shortfall, pypto.add(ineligible, blocked))

    base = pypto.sub(priority, pypto.mul(replay_eta, ETA_STRIDE))
    score = pypto.sub(base, pypto.mul(denied, DENY_PENALTY))

    best = pypto.amax(score, -1, keepdim=True)
    best_or_zero = pypto.mul(pypto.add(best, pypto.abs(best)), 0.5)
    match = pypto.add(pypto.sub(score, best_or_zero), 1.0)
    output[:] = pypto.mul(pypto.add(match, pypto.abs(match)), 0.5)


def _fixture():
    """构造快照和输入，不在 host 计算可行性、分数或胜者供候选使用。

    DMA credit/行数是非负整数计数；ineligible/blocked 为 0 或 1；
    replay_eta 是目标档位距下一次可用 replay 的整数微秒 [0, 65535]。
    对可行列，16us 编码步长保证 1us 的 ETA 优先于所有 tie-break；
    同 ETA 选小档，再选小 worker ID。这里的 16 是分数步长，不是时间粒度。
    合法分数为正且可精确表示；任意缺额或阻塞至少扣 2**20。
    """
    generator = torch.Generator().manual_seed(0)
    dma_need = torch.randint(1, 13, ROW_SHAPE, generator=generator)
    row_need = torch.randint(1, 8, ROW_SHAPE, generator=generator)
    ineligible = torch.zeros(ROW_SHAPE, dtype=torch.int64)
    ineligible[::9] = 1
    dma_free = torch.randint(2, 12, LANE_SHAPE, generator=generator)
    row_free = torch.randint(1, 8, LANE_SHAPE, generator=generator)
    replay_eta = torch.randint(20, 400, LANE_SHAPE, generator=generator)
    blocked = torch.zeros(LANE_SHAPE, dtype=torch.int64)

    dma_free[0, :4] = torch.tensor([1, 8, 8, 8])
    row_free[0, :4] = torch.tensor([8, 1, 8, 8])
    replay_eta[0, :4] = torch.tensor([0, 0, 4, 4])
    blocked[0, 4] = 1
    replay_eta[0, 4] = 0
    dma_free[0, 4] = 8
    row_free[0, 4] = 8

    ineligible[:5, 0] = torch.tensor([0, 0, 0, 0, 1])
    dma_need[:5, 0] = torch.tensor([8, 1, 8, 64, 1])
    row_need[:5, 0] = torch.tensor([8, 8, 1, 64, 1])

    lane = torch.arange(LANES).reshape(LANE_SHAPE)
    real_lane = lane < ROUTES
    blocked[~real_lane] = 1
    replay_eta[~real_lane] = 0
    priority = torch.where(real_lane, ETA_MAX * 16 + 15 - lane, -1)

    eligible = (
        (ineligible == 0)
        & (blocked == 0)
        & real_lane
        & (dma_need <= dma_free)
        & (row_need <= row_free)
    )
    ordering = replay_eta * LANES + lane
    winner = torch.where(
        eligible, ordering, (ETA_MAX + 1) * LANES
    ).argmin(dim=-1, keepdim=True)
    expected = (eligible & (lane == winner)).to(torch.float32)
    inputs = (
        dma_need, row_need, ineligible, dma_free, row_free,
        replay_eta, blocked, priority,
    )
    return inputs, expected


def build():
    torch.npu.set_device(0)
    host_inputs, expected = _fixture()
    device_inputs = tuple(value.to(torch.float32).npu() for value in host_inputs)
    (
        dma_need, row_need, ineligible, dma_free, row_free,
        replay_eta, blocked, priority,
    ) = device_inputs
    out_pto = torch.empty(OUTPUT_SHAPE, dtype=torch.float32, device="npu")
    out_ref = torch.empty_like(out_pto)
    expected_npu = expected.npu()

    def pto_fn():
        steer_p(*device_inputs, out_pto)

    def cann_fn():
        dma_short = torch.relu(torch.sub(dma_need, dma_free))
        row_short = torch.relu(torch.sub(row_need, row_free))
        denied = (dma_short + row_short) + (ineligible + blocked)
        base = torch.add(priority, replay_eta, alpha=-ETA_STRIDE)
        score = torch.add(base, denied, alpha=-DENY_PENALTY)
        best = torch.amax(score, dim=-1, keepdim=True).clamp_min_(0.0)
        match = torch.sub(score, best).add_(1.0)
        torch.clamp_min(match, 0.0, out=out_ref)

    def check_fn():
        pto_fn()
        cann_fn()
        maxdiff = torch.stack((
            (out_pto - out_ref).abs().amax(),
            (out_pto - expected_npu).abs().amax(),
            (out_ref - expected_npu).abs().amax(),
        )).amax()
        return maxdiff.item()

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=0.01)
