# pto_worker_step_submit_ring_pack_ext10

- Subsystem: `worker`
- Target tree: `vllm-ascend`
- Mount class: `standalone`
- Change: +20/-2 lines across 1 file(s): `vllm_ascend/device_allocator/sleep_mem_optimized.py`
- Status: reference stack member (`stacks/reference-128k`)
- Measured: 128K long-context end-to-end: +0.41%

Apply: `git apply components/worker/pto_worker_step_submit_ring_pack_ext10/pto_worker_step_submit_ring_pack_ext10.patch` at the root of the pinned `vllm-ascend` tree (see BASELINE.md).
