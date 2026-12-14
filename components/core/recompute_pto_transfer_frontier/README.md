# recompute_pto_transfer_frontier

Optional PTO recompute/transfer frontier implementation.  The supplied scheduler call site is CPU-side request finalization, not a device-side victim-selection operation. It must retain its original abort semantics until a real device producer and consumer are identified.  This module exposes the device cost-estimation stage independently. It does not claim that CPU scheduler finalization is accel

- Subsystem: `core`
- Target tree: `vllm-ascend`
- Mount class: `standalone`
- Change: +146/-2 lines across 2 file(s): `vllm_ascend/core/pto_recompute_transfer_frontier.py`, `vllm_ascend/core/recompute_scheduler.py`
- Added symbols: `def _get_kernel`, `def frontier`, `def _signature`, `def prepare_frontier`, `def run_frontier`, `def finish_recomputed_request`
- Status: reference stack member (`stacks/reference-128k`)

Apply: `git apply components/core/recompute_pto_transfer_frontier/recompute_pto_transfer_frontier.patch` at the root of the pinned `vllm-ascend` tree (see BASELINE.md).
