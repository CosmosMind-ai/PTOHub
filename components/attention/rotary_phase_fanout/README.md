# rotary_phase_fanout

Optional PTO lowering for a live FP32 RoPE phase multiply.  Set VLLM_ASCEND_PTO_ROPE_PHASE=1 before constructing the model. A lookup-only forward remains native: its cos/sin tables are not inputs to the phase kernel.

- Subsystem: `attention`
- Target tree: `vllm-ascend`
- Mount class: `standalone`
- Change: +105/-0 lines across 2 file(s): `vllm_ascend/models/deepseek_v41/model.py`, `vllm_ascend/models/deepseek_v41/pto_rotary_phase_fanout.py`
- Added symbols: `def _make_kernel`, `def phase_once`, `def _phase`, `class _PhaseDispatch`, `def __torch_dispatch__`, `def enable_pto_phase`
- Runtime gate: **disabled by default**; enable with `VLLM_ASCEND_PTO_ROPE_PHASE=1`
- Kernel bench: 63.8 us vs reference 436.5 us (x6.84, maxdiff 0.0)

Apply: `git apply components/attention/rotary_phase_fanout/rotary_phase_fanout.patch` at the root of the pinned `vllm-ascend` tree (see BASELINE.md).
