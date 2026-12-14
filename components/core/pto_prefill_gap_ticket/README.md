# pto_prefill_gap_ticket

Whether scheduling ``request`` in this step computes prompt tokens.  This is the gate's working definition of "the request is prefilling": its computed token count is still below its prompt length (the same boundary the P2 crash/pollution repro exercises). Decode requests with in-flight output placeholders reported as ``is_prefill_chunk`` (PP/async pipelining) are deliberately *not* treated as pre

- Subsystem: `core`
- Target tree: `vllm`
- Mount class: `standalone`
- Change: +49/-0 lines across 1 file(s): `vllm/v1/core/sched/scheduler.py`
- Added symbols: `def _gate_is_prefill_request`, `def _gate_has_prefill_work`
- Status: reference stack member (`stacks/reference-128k`)
- Measured: 128K long-context end-to-end: +0.60%

Apply: `git apply components/core/pto_prefill_gap_ticket/pto_prefill_gap_ticket.patch` at the root of the pinned `vllm` tree (see BASELINE.md).
