import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""hbg_ep_receive_into_fold — FULL_DECODE_ONLY, T=96.

ABI: EP 按 [6, 96, 5120] lane-major 写入连续 BF16 缓冲。第 l 路第 t
行是 token t 的已加权贡献；缺席路和 padding 贡献由生产者完整写零。
归并以 FP32 累加六路贡献和传入残差，仅在写出时转回 BF16。若生产
回包仍按 peer/expert 排列，或尚未加权，不适用此 ABI；不新增重排。

bind_receive_fold() 是生产挂接点。独立运行时用六次设备拷贝模拟回包，
不假装执行 HCCL。默认对照是同一模拟接收 → 连续暂存拷贝 → CANN 归并。
EP_COPY_ONLY=1 时对照改用相同 PTO 归并，隔离暂存拷贝的关键路径成本。

CAP_BENCH 给出整段 graph replay 设备时间，不是实网首包时间。生产筛选
需用真实 EP 后端的首包可见标记到残差写完做 A/B；以同归并对照的净节省
>=15 us 为门槛，并用设备 trace 确认暂存拷贝确实消失。
"""
import math
import os

import torch
import torch_npu
import pypto

import cap_bench_lib


T, H, LANES = 96, 5120, 6
PAYLOAD_SHAPE = (LANES, T, H)
RESIDUAL_SHAPE = (T, H)


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def fold_p(
    lane0: pypto.Tensor((T, H), pypto.DT_BF16),
    lane1: pypto.Tensor((T, H), pypto.DT_BF16),
    lane2: pypto.Tensor((T, H), pypto.DT_BF16),
    lane3: pypto.Tensor((T, H), pypto.DT_BF16),
    lane4: pypto.Tensor((T, H), pypto.DT_BF16),
    lane5: pypto.Tensor((T, H), pypto.DT_BF16),
    residual: pypto.Tensor((T, H), pypto.DT_BF16),
    out: pypto.Tensor((T, H), pypto.DT_BF16),
):
    pypto.set_vec_tile_shapes(4, 1024)
    acc01 = pypto.add(pypto.cast(lane0, pypto.DT_FP32),
                      pypto.cast(lane1, pypto.DT_FP32))
    acc012 = pypto.add(acc01, pypto.cast(lane2, pypto.DT_FP32))
    acc0123 = pypto.add(acc012, pypto.cast(lane3, pypto.DT_FP32))
    acc01234 = pypto.add(acc0123, pypto.cast(lane4, pypto.DT_FP32))
    acc012345 = pypto.add(acc01234, pypto.cast(lane5, pypto.DT_FP32))
    total = pypto.add(acc012345, pypto.cast(residual, pypto.DT_FP32))
    out[:] = pypto.cast(total, pypto.DT_BF16)


def _bind_fold(slab, residual, out):
    lane0, lane1, lane2, lane3, lane4, lane5 = slab.unbind(dim=0)

    def consume():
        fold_p(lane0, lane1, lane2, lane3, lane4, lane5, residual, out)

    return consume


def _bind_receive_path(receive_into, slab, comm_stream, consume):
    begin = torch.npu.Event()
    ready = torch.npu.Event()

    def run():
        compute_stream = torch.npu.current_stream()
        begin.record(compute_stream)
        with torch.npu.stream(comm_stream):
            comm_stream.wait_event(begin)
            receive_into(slab)
            ready.record(comm_stream)
        compute_stream.wait_event(ready)
        consume()

    return run


def bind_receive_fold(receive_into, slab, residual, out, comm_stream):
    """捕获前绑定调用方的持久缓冲；回放时不重新创建视图。

    receive_into(slab) 必须把六路写入及其设备可见性排序到当前通信流。
    如果 EP 使用内部流，回调必须先在当前流上挂入真实完成依赖；
    仅提交异步接收、尚未建立完成依赖，不满足契约。

    residual 必须在调用流上就绪；out 不得与输入重叠。同一 slab/事件
    实例不得跨并发 replay 复用。若还有其他 slab 读者，复用前也必须
    等待这些读者结束。
    """
    for tensor, shape in (
        (slab, PAYLOAD_SHAPE),
        (residual, RESIDUAL_SHAPE),
        (out, RESIDUAL_SHAPE),
    ):
        if (
            tuple(tensor.shape) != shape
            or tensor.dtype != torch.bfloat16
            or tensor.device != slab.device
            or slab.device.type != "npu"
            or not tensor.is_contiguous()
        ):
            raise ValueError("Expected contiguous BF16 NPU buffers for the T=96 ABI")

    return _bind_receive_path(
        receive_into, slab, comm_stream, _bind_fold(slab, residual, out)
    )


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)
    device = torch.device("npu:0")
    copy_only = os.environ.get("EP_COPY_ONLY") == "1"

    wire = torch.randn(PAYLOAD_SHAPE, dtype=torch.float32)
    wire = wire.mul(0.25).to(device=device, dtype=torch.bfloat16)
    residual = torch.randn(RESIDUAL_SHAPE, dtype=torch.float32)
    residual = residual.mul(0.25).to(device=device, dtype=torch.bfloat16)

    rx_pto = torch.empty_like(wire)
    rx_cann = torch.empty_like(wire)
    stage = torch.empty_like(wire)
    out_pto = torch.empty_like(residual)
    out_cann = torch.empty_like(residual)
    out_oracle = torch.empty_like(residual)
    route_sum = torch.empty(RESIDUAL_SHAPE, device=device, dtype=torch.float32)
    total = torch.empty_like(route_sum)

    source_lanes = wire.unbind(dim=0)
    pto_transfers = tuple(zip(rx_pto.unbind(dim=0), source_lanes))
    cann_transfers = tuple(zip(rx_cann.unbind(dim=0), source_lanes))

    def mock_receive_into(slab):
        transfers = pto_transfers if slab is rx_pto else cann_transfers
        for destination, source in transfers:
            destination.copy_(source)

    def cann_fold(destination):
        torch.sum(stage, dim=(0,), dtype=torch.float32, out=route_sum)
        torch.add(route_sum, residual, out=total)
        destination.copy_(total)

    if copy_only:
        fold_staged = _bind_fold(stage, residual, out_cann)
    else:
        def fold_staged():
            cann_fold(out_cann)

    def consume_staged():
        stage.copy_(rx_cann)
        fold_staged()

    pto_fn = bind_receive_fold(
        mock_receive_into, rx_pto, residual, out_pto, torch.npu.Stream()
    )
    cann_fn = _bind_receive_path(
        mock_receive_into, rx_cann, torch.npu.Stream(), consume_staged
    )

    def check_fn():
        out_pto.fill_(float("nan"))
        out_cann.fill_(float("nan"))
        pto_fn()
        cann_fn()
        cann_fold(out_oracle)
        pto_diff = (out_pto.float() - out_oracle.float()).abs().amax()
        cann_diff = (out_cann.float() - out_oracle.float()).abs().amax()
        maxdiff = torch.maximum(pto_diff, cann_diff).item()
        return maxdiff if math.isfinite(maxdiff) else float("inf")

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=0.008)
