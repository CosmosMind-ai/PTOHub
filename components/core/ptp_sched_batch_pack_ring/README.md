# ptp_sched_batch_pack_ring

- Subsystem: `core`
- Target tree: `vllm`
- Mount class: `standalone`
- Change: +79/-3 lines across 1 file(s): `vllm/v1/core/sched/scheduler.py`
- Status: reference stack member (`stacks/reference-128k`)
- Measured: 128K long-context end-to-end: +0.32%

Apply: `git apply components/core/ptp_sched_batch_pack_ring/ptp_sched_batch_pack_ring.patch` at the root of the pinned `vllm` tree (see BASELINE.md).
