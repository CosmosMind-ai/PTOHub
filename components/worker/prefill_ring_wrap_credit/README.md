# prefill_ring_wrap_credit

Label profiled worker steps for copy attribution, not device timing.

- Subsystem: `worker`
- Target tree: `vllm-ascend`
- Mount class: `standalone`
- Change: +35/-0 lines across 1 file(s): `vllm_ascend/worker/worker.py`
- Added symbols: `def _trace_prefill_ring_wrap_credit`, `def execute_with_trace`
- Kernel bench: 160.8 us vs reference 168.2 us (x1.05, maxdiff 0.0078125)

Apply: `git apply components/worker/prefill_ring_wrap_credit/prefill_ring_wrap_credit.patch` at the root of the pinned `vllm-ascend` tree (see BASELINE.md).
