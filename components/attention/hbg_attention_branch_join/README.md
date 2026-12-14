# hbg_attention_branch_join

Use CANN for unsupported inputs, cold captures, and PTO launch errors.

- Subsystem: `attention`
- Target tree: `vllm-ascend`
- Mount class: `standalone`
- Change: +96/-1 lines across 2 file(s): `vllm_ascend/models/deepseek_v41/pto_hbg_attention_branch_join.py`, `vllm_ascend/models/deepseek_v41/compressor.py`
- Added symbols: `def _make_kernel`, `def rms_norm`, `def _launch`, `def _try_pto`, `def rms_norm`
- Status: reference stack member (`stacks/reference-128k`)

Apply: `git apply components/attention/hbg_attention_branch_join/hbg_attention_branch_join.patch` at the root of the pinned `vllm-ascend` tree (see BASELINE.md).
