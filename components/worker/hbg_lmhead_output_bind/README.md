# hbg_lmhead_output_bind

Fall back before dispatch; never retry a possibly enqueued collective.

- Subsystem: `worker`
- Target tree: `vllm-ascend`
- Mount class: `standalone`
- Change: +89/-1 lines across 2 file(s): `vllm_ascend/worker/v2/pto_lmhead_output_bind.py`, `vllm_ascend/worker/v2/model_runner.py`
- Added symbols: `def _final_norm_kernel`, `def final_norm`, `def prepare_final_norm`, `def compute_logits_with_output_binding`
- Status: reference stack member (`stacks/reference-128k`)

Apply: `git apply components/worker/hbg_lmhead_output_bind/hbg_lmhead_output_bind.patch` at the root of the pinned `vllm-ascend` tree (see BASELINE.md).
