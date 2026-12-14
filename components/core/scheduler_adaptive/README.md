# scheduler_adaptive

- Subsystem: `core`
- Target tree: `vllm`
- Mount class: `standalone`
- Change: +33/-0 lines across 1 file(s): `vllm/v1/core/sched/scheduler.py`
- Runtime gate: `V41_ADAPTIVE_BAT=1`
- Status: reference stack member (`stacks/reference-128k`)
- Measured: 128K e2e: neutral-to-positive (c16 +0.6% / c8 +0.7%); 2048 e2e: c8 260.7 tok/s (+2.3%), c16 373.7 tok/s

Apply: `git apply components/core/scheduler_adaptive/scheduler_adaptive.patch` at the root of the pinned `vllm` tree (see BASELINE.md).
