# hbg_lmhead_sampler_alias

Fall back before entering the sampler tail; never retry sampling.

- Subsystem: `worker`
- Target tree: `vllm-ascend`
- Mount class: `standalone`
- Change: +95/-1 lines across 2 file(s): `vllm_ascend/worker/v2/pto_lmhead_sampler_alias.py`, `vllm_ascend/worker/v2/model_runner.py`
- Added symbols: `def _make_kernel`, `def sampler_first`, `def _normalize`, `def sample_with_alias`
- Status: reference stack member (`stacks/reference-128k`)

Apply: `git apply components/worker/hbg_lmhead_sampler_alias/hbg_lmhead_sampler_alias.patch` at the root of the pinned `vllm-ascend` tree (see BASELINE.md).
