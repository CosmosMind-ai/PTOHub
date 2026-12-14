# hbg_ingress_fence_prefix_coalesce

Run the host-side handoff policy outside graph capture and replay.  The ring adapter supplies a snapshot certifying contiguous, successful, visible completion. The range ack must atomically revalidate the domain, head and readiness before advancing the head; False means no effects. Pass no range callback if the ring cannot provide that guarantee. The finish callback acks the remaining tickets thro

- Subsystem: `worker`
- Target tree: `vllm-ascend`
- Mount class: `standalone`
- Change: +44/-0 lines across 1 file(s): `vllm_ascend/worker/worker.py`
- Added symbols: `class IngressPrefixNotCommitted`, `def _execute_ingress_handoff`
- Kernel bench: 45.1 us vs reference 86.4 us (x1.92, maxdiff 0.0)

Apply: `git apply components/worker/hbg_ingress_fence_prefix_coalesce/hbg_ingress_fence_prefix_coalesce.patch` at the root of the pinned `vllm-ascend` tree (see BASELINE.md).
