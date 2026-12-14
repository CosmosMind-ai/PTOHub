import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""T=96, H=5120 的 decode fork/join 捕获近似基准。"""

import torch
import torch_npu
import pypto

import cap_bench_lib


TOKENS = 96
HIDDEN = 5120
INTERMEDIATE = 2304
EXPERTS = 384
TOP_K = 6
EPS = 1e-6
ROUTE_GAIN = 2.5


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def store_shared(
    shared: pypto.Tensor((TOKENS, HIDDEN), pypto.DT_BF16),
    output: pypto.Tensor((TOKENS, HIDDEN), pypto.DT_BF16),
):
    pypto.set_vec_tile_shapes(4, 1280)
    output[:] = shared


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)
    device = torch.device("npu:0")

    def normal(shape, dtype, scale=1.0):
        return torch.randn(shape, dtype=torch.float32).mul_(scale).to(
            device=device, dtype=dtype
        )

    hidden_in = normal((TOKENS, HIDDEN), torch.bfloat16)
    norm_weight = torch.ones((HIDDEN,), dtype=torch.bfloat16, device=device)
    router_weight = normal((HIDDEN, EXPERTS), torch.bfloat16, HIDDEN ** -0.5)
    router_bias = normal((EXPERTS,), torch.float32, 0.01)
    expert_gain = torch.linspace(0.5, 1.5, EXPERTS, dtype=torch.float32).to(device)

    gate_up_weight = normal(
        (HIDDEN, 2 * INTERMEDIATE), torch.bfloat16, HIDDEN ** -0.5
    )
    down_weight = normal(
        (INTERMEDIATE, HIDDEN), torch.bfloat16, INTERMEDIATE ** -0.5
    )

    def buffers():
        return (
            torch.empty((TOKENS, TOP_K), dtype=torch.int64, device=device),
            torch.empty((TOKENS, TOP_K), dtype=torch.float32, device=device),
            torch.empty_like(hidden_in),
            torch.empty_like(hidden_in),
        )

    pto_out = buffers()
    cann_out = buffers()
    shared_stream = torch.npu.Stream(device=device)
    norm_ready = torch.npu.Event(enable_timing=False)
    shared_done = torch.npu.Event(enable_timing=False)

    def normalize():
        return torch_npu.npu_rms_norm(hidden_in, norm_weight, epsilon=EPS)[0]

    def run_routed(normalized, ids_out, weights_out):
        scores = torch.mm(normalized, router_weight).float().sigmoid()
        _, ids = torch.topk(scores + router_bias, TOP_K, dim=-1, sorted=True)
        weights = scores.gather(-1, ids)
        weights = (weights / weights.sum(dim=-1, keepdim=True)) * ROUTE_GAIN
        ids_out.copy_(ids)
        weights_out.copy_(weights)

        gains = expert_gain.index_select(0, ids.reshape(-1)).reshape(TOKENS, TOP_K)
        token_gain = (weights * gains).sum(dim=-1, keepdim=True)
        return (normalized.float() * token_gain).to(torch.bfloat16)

    def run_shared(normalized, shared_out):
        gate_up = torch.mm(normalized, gate_up_weight)
        gate, up = gate_up.chunk(2, dim=-1)
        activated = torch.nn.functional.silu(gate) * up
        shared = torch.mm(activated, down_weight)
        store_shared(shared, shared_out)

    def pto_fn():
        ids_out, weights_out, shared_out, joined_out = pto_out
        main_stream = torch.npu.current_stream(device)
        normalized = normalize()
        norm_ready.record(main_stream)

        with torch.npu.stream(shared_stream):
            shared_stream.wait_event(norm_ready)
            run_shared(normalized, shared_out)
            shared_done.record(shared_stream)

        routed = run_routed(normalized, ids_out, weights_out)
        main_stream.wait_event(shared_done)
        torch.add(routed, shared_out, out=joined_out)

    def cann_fn():
        ids_out, weights_out, shared_out, joined_out = cann_out
        normalized = normalize()
        routed = run_routed(normalized, ids_out, weights_out)
        run_shared(normalized, shared_out)
        torch.add(routed, shared_out, out=joined_out)

    def compare():
        pto_fn()
        cann_fn()

        same_ids = (pto_out[0] == cann_out[0]).all()
        maxdiff = (pto_out[1] - cann_out[1]).abs().amax()
        for actual, expected in zip(pto_out[2:], cann_out[2:]):
            error = (actual.float() - expected.float()).abs().amax()
            maxdiff = torch.maximum(maxdiff, error)

        return torch.where(
            same_ids & torch.isfinite(maxdiff),
            maxdiff,
            torch.full_like(maxdiff, float("inf")),
        ).item()

    def check_fn():
        """在捕获外预热 JIT 和事件，并检查两组输入。"""
        first = compare()
        hidden_in.neg_()
        try:
            second = compare()
        finally:
            hidden_in.neg_()
            torch.npu.synchronize()
        return max(first, second)

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=0.02)
