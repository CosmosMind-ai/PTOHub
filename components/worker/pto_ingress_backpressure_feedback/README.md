# pto_ingress_backpressure_feedback

- Subsystem: `worker`
- Target tree: `vllm-ascend`
- Mount class: `standalone`
- Change: +18/-2 lines across 1 file(s): `vllm_ascend/worker/worker.py`
- Status: reference stack member (`stacks/reference-128k`)
- Measured: 128K long-context end-to-end: +0.64%

Apply: `git apply components/worker/pto_ingress_backpressure_feedback/pto_ingress_backpressure_feedback.patch` at the root of the pinned `vllm-ascend` tree (see BASELINE.md).
