# sealed_ingress_deadline_order__polish1

Optional PTO recompute/transfer frontier implementation.  The supplied scheduler call site is CPU-side request finalization, not a device-side victim-selection operation. It must retain its original abort semantics until a real device producer and consumer are identified.  This module exposes the device cost-estimation stage independently. It does not claim that CPU scheduler finalization is accel

- Subsystem: `platform`
- Target tree: `vllm-ascend`
- Mount class: `standalone`
- Change: +152/-0 lines across 1 file(s): `vllm_ascend/core/pto_recompute_transfer_frontier.py`
- Added symbols: `def _get_kernel`, `def frontier`, `def _frontier_key`, `def _validate_frontier_tensors`, `def _signature`, `def prepare_frontier`
- Status: reference stack member (`stacks/reference-128k`)
- Measured: 128K long-context end-to-end: +0.46%

Apply: `git apply components/platform/sealed_ingress_deadline_order__polish1/sealed_ingress_deadline_order__polish1.patch` at the root of the pinned `vllm-ascend` tree (see BASELINE.md).
