# sched_prefix_fanout_tiebreak

Parse V41_ADAPTIVE_BAT; None = adaptive budget disabled.  ``1``/``true``/… ⇒ ``(low=2048, high=0, thresh=8)`` where ``high=0`` means "the launch-time max_num_scheduled_tokens" (resolved lazily in schedule(), since the attribute does not exist yet when __init__ starts). An explicit ``"LOW,HIGH,THRESH"`` overrides. Invalid values warn and disable. Whether the admission gate is enabled (default: off)

- Subsystem: `core`
- Target tree: `vllm`
- Mount class: `standalone`
- Change: +76/-0 lines across 1 file(s): `vllm/v1/core/sched/scheduler.py`
- Added symbols: `def _adaptive_bat_config`, `def _admission_gate_enabled`, `def _parse_admission_gate_value`
- Status: reference stack member (`stacks/reference-128k`)
- Measured: 128K long-context end-to-end: +0.42%

Apply: `git apply components/core/sched_prefix_fanout_tiebreak/sched_prefix_fanout_tiebreak.patch` at the root of the pinned `vllm` tree (see BASELINE.md).
