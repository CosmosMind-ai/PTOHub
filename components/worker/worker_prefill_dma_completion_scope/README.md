# worker_prefill_dma_completion_scope

- Subsystem: `worker`
- Target tree: `vllm-ascend`
- Mount class: `standalone`
- Change: +9/-1 lines across 1 file(s): `vllm_ascend/worker/model_runner_v1.py`
- Status: reference stack member (`stacks/reference-128k`)
- Measured: 128K long-context end-to-end: +0.67%

Apply: `git apply components/worker/worker_prefill_dma_completion_scope/worker_prefill_dma_completion_scope.patch` at the root of the pinned `vllm-ascend` tree (see BASELINE.md).
