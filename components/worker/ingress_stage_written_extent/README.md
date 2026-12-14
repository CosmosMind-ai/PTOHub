# ingress_stage_written_extent

- Subsystem: `worker`
- Target tree: `vllm-ascend`
- Mount class: `standalone`
- Change: +10/-2 lines across 1 file(s): `vllm_ascend/worker/model_runner_v1.py`
- Kernel bench: 39.6 us vs reference 201.0 us (x5.08, maxdiff 0.0)

Apply: `git apply components/worker/ingress_stage_written_extent/ingress_stage_written_extent.patch` at the root of the pinned `vllm-ascend` tree (see BASELINE.md).
