import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""40 层版本确认、绑定选择和整表物化的静态设备近似。

版本是每层统一的 0/1 标签，在行内展开以避免依赖广播或比较类
PyPTO API。绑定是可精确比较的 BF16 代理值，不是设备指针。
T 是代理表的逻辑行宽，物理行宽填充到 128 元素的倍数。
快照只保证同一有序流上的后继消费者可读，不支持并发原子发布。
"""

import os

import cap_bench_lib
import pypto
import torch
import torch_npu


LAYERS = 40
T = int(os.environ.get("CAP_T", "192"))
if T not in (24, 96, 192):
    raise ValueError("CAP_T must be 24, 96, or 192")

WIDTH = ((T + 127) // 128) * 128


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def prepare_p(
    active_versions: pypto.Tensor((LAYERS, WIDTH), pypto.DT_BF16),
    requested_versions: pypto.Tensor((LAYERS, WIDTH), pypto.DT_BF16),
    active_bindings: pypto.Tensor((LAYERS, WIDTH), pypto.DT_BF16),
    requested_bindings: pypto.Tensor((LAYERS, WIDTH), pypto.DT_BF16),
    staged_bindings: pypto.Tensor((LAYERS, WIDTH), pypto.DT_BF16),
):
    pypto.set_vec_tile_shapes(4, 128)
    version_delta = requested_versions - active_versions
    changed = version_delta * version_delta
    binding_delta = requested_bindings - active_bindings
    staged_bindings[:] = active_bindings + changed * binding_delta


def build():
    torch.npu.set_device(0)

    layer_ids = torch.arange(LAYERS, dtype=torch.int64)
    lane_ids = torch.arange(WIDTH, dtype=torch.int64)
    active_bits = layer_ids.remainder(2)
    no_switch = active_bits
    all_switch = 1 - active_bits
    mixed_switch = torch.where(
        layer_ids.remainder(3) != 0, all_switch, active_bits
    )

    def version_table(bits):
        return bits[:, None].expand(LAYERS, WIDTH).to(torch.bfloat16).contiguous()

    active_host = (
        (layer_ids[:, None] * 7 + lane_ids[None, :] * 3).remainder(31) - 15
    ).to(torch.bfloat16)
    requested_host = active_host + 17

    active_versions = version_table(active_bits).npu()
    requested_versions = version_table(mixed_switch).npu()
    active_bindings = active_host.npu()
    requested_bindings = requested_host.npu()
    staged_pto = torch.empty_like(active_bindings)
    staged_cann = torch.empty_like(active_bindings)
    snapshot_pto = torch.empty_like(active_bindings)
    snapshot_cann = torch.empty_like(active_bindings)

    layer_views = tuple(
        (
            active_versions[layer],
            requested_versions[layer],
            active_bindings[layer],
            requested_bindings[layer],
            staged_cann[layer],
        )
        for layer in range(LAYERS)
    )

    def pto_fn():
        prepare_p(
            active_versions,
            requested_versions,
            active_bindings,
            requested_bindings,
            staged_pto,
        )
        snapshot_pto.copy_(staged_pto)

    def cann_fn():
        for old_version, new_version, old_binding, new_binding, staged in layer_views:
            changed = torch.ne(old_version, new_version)
            torch.where(changed, new_binding, old_binding, out=staged)
        snapshot_cann.copy_(staged_cann)

    def check_fn():
        worst = 0.0
        for next_bits in (no_switch, all_switch, mixed_switch):
            requested_versions.copy_(version_table(next_bits).npu())
            expected = torch.where(
                (next_bits != active_bits)[:, None], requested_host, active_host
            ).npu()

            pto_fn()
            cann_fn()
            torch.npu.synchronize()

            for actual, reference in (
                (snapshot_pto, expected),
                (snapshot_cann, expected),
                (snapshot_pto, snapshot_cann),
            ):
                error = (actual.float() - reference.float()).abs().max().item()
                if not (error < float("inf")):
                    worst = float("inf")
                else:
                    worst = max(worst, error)

        return worst

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=1e-6)
