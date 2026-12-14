# pto_prefill_param_extent_coloring

- Subsystem: `worker`
- Target tree: `vllm-ascend`
- Mount class: `standalone`
- Change: +19/-1 lines across 1 file(s): `vllm_ascend/worker/model_runner_v1.py`
- Status: reference stack member (`stacks/reference-128k`)
- Measured: 128K long-context end-to-end: +0.73%

Apply: `git apply components/worker/pto_prefill_param_extent_coloring/pto_prefill_param_extent_coloring.patch` at the root of the pinned `vllm-ascend` tree (see BASELINE.md).
