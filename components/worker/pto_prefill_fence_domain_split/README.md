# pto_prefill_fence_domain_split

- Subsystem: `worker`
- Target tree: `vllm-ascend`
- Mount class: `standalone`
- Change: +17/-3 lines across 1 file(s): `vllm_ascend/worker/worker.py`
- Status: reference stack member (`stacks/reference-128k`)
- Measured: 128K long-context end-to-end: +0.60%

Apply: `git apply components/worker/pto_prefill_fence_domain_split/pto_prefill_fence_domain_split.patch` at the root of the pinned `vllm-ascend` tree (see BASELINE.md).
