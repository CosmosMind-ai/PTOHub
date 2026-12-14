#!/usr/bin/env python3
# Copyright 2026 CosmosMind
# SPDX-License-Identifier: Apache-2.0
"""cap_bench_lib.py — 捕获时代 bench 帮助库(注入到候选同目录, 候选 import 使用)。

为什么: 生产 decode 跑在 FULL_DECODE_ONLY 图捕获下, launch 地板消失,
**设备时间才是货币**。eager 总耗时含 ~131us/次 launch, 用它初筛会把
"设备快但 launch 贵"的赢家错杀、把"靠少 launch 赢 eager"的输家错放。

本库提供:
  time_captured(fn, n_inner=8, n_replay=30) -> float us/call (纯设备时间)
      预热 fn → 把 n_inner 次 fn() 录进一个 NPUGraph → replay n_replay 次计时
      / (n_inner*n_replay)。若捕获抛异常返回 None (= 该形态不可捕获, 生产不可挂)。
  time_eager(fn, n=50) -> float us/call (含 launch, 仅参考)
  verdict(pto_us, cann_us) -> 打印 CAP_BENCH 行供 harness 解析

候选约定 (kernel_cap.py):
  def build(): 返回 (pto_fn, cann_fn, check_fn) 三个零参数闭包
    - pto_fn: 一次 PTO 核调用(作用于持久化设备张量)
    - cann_fn: 等价 CANN/torch 算子序列(同输入同输出缓冲)
    - check_fn: 返回 maxdiff (pto vs cann 输出)
  main(): ok = check_fn() < tol; 打印
    CAP_BENCH ok=1 pto_us=.. cann_us=.. capturable=1 maxdiff=..
"""
import torch


def time_eager(fn, n=50, warmup=10):
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    import time
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    torch.npu.synchronize()
    return (time.perf_counter() - t0) / n * 1e6


def time_captured(fn, n_inner=8, n_replay=30, warmup=3):
    """返回纯设备时间 us/call; 不可捕获返回 None。"""
    import time
    s = torch.npu.Stream()
    s.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(s):
        for _ in range(warmup):
            fn()
    torch.npu.current_stream().wait_stream(s)
    torch.npu.synchronize()
    try:
        g = torch.npu.NPUGraph()
        with torch.npu.graph(g):
            for _ in range(n_inner):
                fn()
    except Exception:
        return None
    g.replay()
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_replay):
        g.replay()
    torch.npu.synchronize()
    return (time.perf_counter() - t0) / (n_replay * n_inner) * 1e6


def verdict(pto_fn, cann_fn, maxdiff, tol=0.02):
    """标准收尾: 打印 CAP_BENCH 行。ok 看数值; capturable 看 PTO 能否进图;
    成绩 = 捕获设备时间对比 (cann 侧不可捕获时回退 eager, 并标注 cann_eager=1)。

    注意: 计时与数值门解耦——核即便数值超差, 其设备时间与可捕获性仍是有效工程数据
    (修数值不改计算结构时, 时间基本不变)。故 capturable/pto_us 无论 ok 与否都量。"""
    ok = maxdiff is not None and maxdiff < tol
    pto_us = time_captured(pto_fn)
    capturable = pto_us is not None
    cann_us = time_captured(cann_fn)
    cann_eager = 0
    if cann_us is None:
        cann_us = time_eager(cann_fn)
        cann_eager = 1
    def fmt(v):
        return f"{v:.1f}" if v is not None else "None"
    print(f"CAP_BENCH ok={1 if ok else 0} pto_us={fmt(pto_us)} cann_us={fmt(cann_us)} "
          f"capturable={1 if capturable else 0} cann_eager={cann_eager} "
          f"maxdiff={maxdiff if maxdiff is not None else 'None'}")
    return ok
