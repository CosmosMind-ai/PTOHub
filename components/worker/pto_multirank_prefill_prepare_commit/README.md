# pto_multirank_prefill_prepare_commit

- Subsystem: `worker`
- Target tree: `vllm-ascend`
- Mount class: `standalone`
- Change: +10/-0 lines across 1 file(s): `vllm_ascend/worker/worker.py`
- Status: reference stack member (`stacks/reference-128k`)
- Measured: 128K long-context end-to-end: +0.45%

Apply: `git apply components/worker/pto_multirank_prefill_prepare_commit/pto_multirank_prefill_prepare_commit.patch` at the root of the pinned `vllm-ascend` tree (see BASELINE.md).
