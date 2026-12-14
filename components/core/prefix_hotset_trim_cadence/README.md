# prefix_hotset_trim_cadence

Move short tails ahead of the continuation that would defer them.

- Subsystem: `core`
- Target tree: `vllm`
- Mount class: `standalone`
- Change: +191/-0 lines across 1 file(s): `vllm/v1/core/sched/scheduler.py`
- Added symbols: `def _install_prefix_hotset_trim`, `def select_cold`, `def pop`, `def refresh`, `def _reserve_running_prefill_finishes`
- Runtime gate: `V41_ADAPTIVE_BAT=1`
- Status: reference stack member (`stacks/reference-128k`)
- Measured: 128K long-context end-to-end: +0.36%
- Note: ships the final integrated form; the `pto_prefix_alignment_hysteresis` champion logic is merged into this region in the tested stack.

Apply: `git apply components/core/prefix_hotset_trim_cadence/prefix_hotset_trim_cadence.patch` at the root of the pinned `vllm` tree (see BASELINE.md).
