import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""hbg_shared_router_overlap 的 FULL_DECODE_ONLY 捕获实验。

CAP_T=24/96/192，默认 192。每次运行由 cap_bench_lib 输出一条 CAP_BENCH。

候选在主流执行 PTO router 投影和 CANN 路由，在侧流执行共享专家，
主流在两支输出交付处等待侧流。对照在主流串行执行相同的工作，
router 投影使用 CANN。两边写入各自的持久输出。

此文件覆盖共享专家输出和 routed top-6 元数据的交付边界。自包含
fixture 假定 BF16 router、sigmoid 加校正偏置选专家、归一化原始分数。
共享专家使用 INT4 值域的权重和原生 CANN INT8 GEMM，权重以 INT8
存储。计时包括两次动态 A8 量化、两次投影和 SwiGLU。生产 packed
W4A8 权重格式、routed experts、EP/TP 通信及最终相加需要接入实际
vLLM MoE 层。此处的 replay 时间只与本文件的串行对照比较。生产
100 us 预算需要在同层同拓扑下单独实测。

目标镜像上的算子支持、跨流捕获与设备时间均待实测。
"""

import math
import os

import torch
import torch_npu
import pypto

import cap_bench_lib


H = 5120
I = 2304
E = 384
TOP_K = 6
TOL = 0.02


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def router_t24(
    x: pypto.Tensor((24, H), pypto.DT_BF16),
    w: pypto.Tensor((H, E), pypto.DT_BF16),
    logits: pypto.Tensor((24, E), pypto.DT_BF16),
):
    pypto.set_cube_tile_shapes([16, 16], [128, 128], [128, 128], False)
    logits[:] = pypto.matmul(x, w, pypto.DT_BF16)


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def router_t96(
    x: pypto.Tensor((96, H), pypto.DT_BF16),
    w: pypto.Tensor((H, E), pypto.DT_BF16),
    logits: pypto.Tensor((96, E), pypto.DT_BF16),
):
    pypto.set_cube_tile_shapes([16, 16], [128, 128], [128, 128], False)
    logits[:] = pypto.matmul(x, w, pypto.DT_BF16)


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def router_t192(
    x: pypto.Tensor((192, H), pypto.DT_BF16),
    w: pypto.Tensor((H, E), pypto.DT_BF16),
    logits: pypto.Tensor((192, E), pypto.DT_BF16),
):
    pypto.set_cube_tile_shapes([16, 16], [128, 128], [128, 128], False)
    logits[:] = pypto.matmul(x, w, pypto.DT_BF16)


def build():
    t = int(os.environ.get("CAP_T", "192"))
    router = {24: router_t24, 96: router_t96, 192: router_t192}[t]

    torch.npu.set_device(0)
    generator = torch.Generator(device="cpu").manual_seed(0)
    x = torch.randn((t, H), generator=generator).to(torch.bfloat16).npu()
    router_w = (
        torch.randn((H, E), generator=generator)
        .mul_(H ** -0.5)
        .to(torch.bfloat16)
        .npu()
    )
    route_bias = torch.randn((E,), generator=generator).mul_(0.01).npu()

    gate_up_w = torch.randint(
        -8, 8, (H, 2 * I), generator=generator, dtype=torch.int8
    ).npu()
    down_w = torch.randint(
        -8, 8, (I, H), generator=generator, dtype=torch.int8
    ).npu()
    gate_up_scale = torch.full(
        (2 * I,), 1.0 / (4.6 * math.sqrt(H)), dtype=torch.float32, device=x.device
    )
    down_scale = torch.full(
        (H,), 1.0 / (4.6 * math.sqrt(I)), dtype=torch.float32, device=x.device
    )

    def make_outputs():
        logits = torch.empty((t, E), dtype=torch.bfloat16, device=x.device)
        ids = torch.empty((t, TOP_K), dtype=torch.int64, device=x.device)
        weights = torch.empty((t, TOP_K), dtype=torch.float32, device=x.device)
        shared = torch.empty((t, H), dtype=torch.bfloat16, device=x.device)
        return logits, ids, weights, shared

    p_logits, p_ids, p_weights, p_shared = make_outputs()
    c_logits, c_ids, c_weights, c_shared = make_outputs()
    shared_stream = torch.npu.Stream()
    input_ready = torch.npu.Event()
    shared_ready = torch.npu.Event()

    def shared_native(dst):
        qx, xs = torch_npu.npu_dynamic_quant(x)
        gate_up = torch_npu.npu_quant_matmul(
            qx,
            gate_up_w,
            gate_up_scale,
            pertoken_scale=xs,
            output_dtype=torch.bfloat16,
        )
        act = torch_npu.npu_swiglu(gate_up, dim=-1)
        qa, act_scale = torch_npu.npu_dynamic_quant(act)
        dst.copy_(
            torch_npu.npu_quant_matmul(
                qa,
                down_w,
                down_scale,
                pertoken_scale=act_scale,
                output_dtype=torch.bfloat16,
            )
        )

    def route_native(logits, ids_out, weights_out):
        scores = logits.float().sigmoid()
        _, ids = torch.topk(
            scores + route_bias, TOP_K, dim=-1, largest=True, sorted=True
        )
        weights = scores.gather(-1, ids)
        ids_out.copy_(ids)
        weights_out.copy_(weights / weights.sum(dim=-1, keepdim=True))

    def pto_fn():
        main_stream = torch.npu.current_stream()
        input_ready.record(main_stream)
        shared_stream.wait_event(input_ready)
        with torch.npu.stream(shared_stream):
            shared_native(p_shared)
            shared_ready.record(shared_stream)

        router(x, router_w, p_logits)
        route_native(p_logits, p_ids, p_weights)
        # 实层接入时，主流在此等待前继续执行原生 routed 分支。
        # 最终 MoE combine 在等待之后消费 shared 和 routed 的输出。
        main_stream.wait_event(shared_ready)

    def cann_fn():
        torch.mm(x, router_w, out=c_logits)
        route_native(c_logits, c_ids, c_weights)
        shared_native(c_shared)

    def check_fn():
        pto_fn()
        cann_fn()
        # 仅在捕获外读取结果。路由 ID 必须逐项匹配。
        if not torch.equal(p_ids, c_ids):
            return float("inf")
        maxdiff = torch.stack(
            (
                (p_logits.float() - c_logits.float()).abs().amax(),
                (p_weights - c_weights).abs().amax(),
                (p_shared.float() - c_shared.float()).abs().amax(),
            )
        ).amax().item()
        return maxdiff if math.isfinite(maxdiff) else float("inf")

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=TOL)
