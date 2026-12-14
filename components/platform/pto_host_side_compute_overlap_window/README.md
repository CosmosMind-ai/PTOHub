# pto_host_side_compute_overlap_window

A5: cache decode offsets and avoid a separate cast for int32 input.

- Subsystem: `platform`
- Target tree: `vllm-ascend`
- Mount class: `standalone`
- Change: +10/-7 lines across 1 file(s): `vllm_ascend/device/device_op.py`
- Status: reference stack member (`stacks/reference-128k`)
- Measured: 128K long-context end-to-end: +0.37%

Apply: `git apply components/platform/pto_host_side_compute_overlap_window/pto_host_side_compute_overlap_window.patch` at the root of the pinned `vllm-ascend` tree (see BASELINE.md).
