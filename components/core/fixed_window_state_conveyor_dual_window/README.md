# fixed_window_state_conveyor_dual_window

- Subsystem: `core`
- Target tree: `vllm-ascend`
- Mount class: `standalone`
- Change: +20/-4 lines across 1 file(s): `vllm_ascend/core/scheduler_profiling_chunk.py`
- Kernel bench: 45.0 us vs reference 65.5 us (x1.46, maxdiff 0.0)

Apply: `git apply components/core/fixed_window_state_conveyor_dual_window/fixed_window_state_conveyor_dual_window.patch` at the root of the pinned `vllm-ascend` tree (see BASELINE.md).
