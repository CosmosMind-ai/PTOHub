# fixed_window_state_conveyor_ext_bf16

- Subsystem: `core`
- Target tree: `vllm-ascend`
- Mount class: `standalone`
- Change: +26/-5 lines across 1 file(s): `vllm_ascend/core/scheduler_profiling_chunk.py`
- Kernel bench: 56.6 us vs reference 96.7 us (x1.71, maxdiff 0.0)

Apply: `git apply components/core/fixed_window_state_conveyor_ext_bf16/fixed_window_state_conveyor_ext_bf16.patch` at the root of the pinned `vllm-ascend` tree (see BASELINE.md).
