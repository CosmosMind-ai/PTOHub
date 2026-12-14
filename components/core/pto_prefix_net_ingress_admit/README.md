# pto_prefix_net_ingress_admit

Move short tails ahead of the continuation that would defer them.

- Subsystem: `core`
- Target tree: `vllm`
- Mount class: `standalone`
- Change: +191/-0 lines across 1 file(s): `vllm/v1/core/sched/scheduler.py`
- Added symbols: `def _install_prefix_hotset_trim`, `def select_cold`, `def pop`, `def refresh`, `def _reserve_running_prefill_finishes`
- Status: reference stack member (`stacks/reference-128k`)
- Measured: 128K long-context end-to-end: +0.90%

Apply: `git apply components/core/pto_prefix_net_ingress_admit/pto_prefix_net_ingress_admit.patch` at the root of the pinned `vllm` tree (see BASELINE.md).
