# hbg_rotary_operand_lifetime

Cache only eagerly launched kernels, never position-dependent operands.

- Subsystem: `attention`
- Target tree: `vllm-ascend`
- Mount class: `standalone`
- Change: +105/-1 lines across 2 file(s): `vllm_ascend/models/deepseek_v41/pto_hbg_rotary_operand_lifetime.py`, `vllm_ascend/models/deepseek_v41/indexer.py`
- Added symbols: `def _build_kernel`, `def rotary_p`, `def _pack_phase`, `def _try_rotary`, `def inplace_partial_rotary_mul`
- Status: reference stack member (`stacks/reference-128k`)

Apply: `git apply components/attention/hbg_rotary_operand_lifetime/hbg_rotary_operand_lifetime.patch` at the root of the pinned `vllm-ascend` tree (see BASELINE.md).
