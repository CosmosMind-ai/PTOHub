# worker_prefill_contiguous_stage_fallback

Refuse to submit host staging as a device replay candidate.

- Subsystem: `worker`
- Target tree: `vllm-ascend`
- Mount class: `standalone`
- Change: +214/-0 lines across 1 file(s): `vllm_ascend/models/deepseek_v41/pto_prefill_contiguous_stage_fallback.py`
- Added symbols: `class Field`, `def _bucket_rows`, `def _staged_cat_kernel`, `def _get_kernel`, `def _eligible`, `def _try_stage_impl`
- Status: reference stack member (`stacks/reference-128k`)

Apply: `git apply components/worker/worker_prefill_contiguous_stage_fallback/worker_prefill_contiguous_stage_fallback.patch` at the root of the pinned `vllm-ascend` tree (see BASELINE.md).
