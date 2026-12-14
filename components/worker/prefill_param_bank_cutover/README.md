# prefill_param_bank_cutover

Tag visible new-request prompt work, not all prefill or slab activity.

- Subsystem: `worker`
- Target tree: `vllm-ascend`
- Mount class: `standalone`
- Change: +22/-0 lines across 1 file(s): `vllm_ascend/worker/worker.py`
- Added symbols: `def _new_prompt_dispatch_trace_args`
- Status: reference stack member (`stacks/reference-128k`)
- Measured: 128K long-context end-to-end: +0.32%

Apply: `git apply components/worker/prefill_param_bank_cutover/prefill_param_bank_cutover.patch` at the root of the pinned `vllm-ascend` tree (see BASELINE.md).
