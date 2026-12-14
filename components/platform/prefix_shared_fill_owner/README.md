# prefix_shared_fill_owner

Launch a warmed specialization or use the native RMSNorm.

- Subsystem: `platform`
- Target tree: `vllm-ascend`
- Mount class: `standalone`
- Change: +80/-1 lines across 2 file(s): `vllm_ascend/models/deepseek_v41/pto_prefix_shared_fill_owner.py`, `vllm_ascend/models/deepseek_v41/compressor.py`
- Added symbols: `def _make_kernel`, `def fill_owner_p`, `def _try_pto`, `def rms_norm`
- Status: reference stack member (`stacks/reference-128k`)

Apply: `git apply components/platform/prefix_shared_fill_owner/prefix_shared_fill_owner.patch` at the root of the pinned `vllm-ascend` tree (see BASELINE.md).
