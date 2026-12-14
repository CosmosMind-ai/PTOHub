# pto_ring_cross_direction_overlap

- Subsystem: `worker`
- Target tree: `vllm-ascend`
- Mount class: `standalone`
- Change: +42/-1 lines across 1 file(s): `vllm_ascend/worker/worker.py`
- Status: reference stack member (`stacks/reference-128k`)
- Measured: 128K long-context end-to-end: +0.90%

Apply: `git apply components/worker/pto_ring_cross_direction_overlap/pto_ring_cross_direction_overlap.patch` at the root of the pinned `vllm-ascend` tree (see BASELINE.md).
