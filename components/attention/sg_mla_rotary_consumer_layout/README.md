# sg_mla_rotary_consumer_layout

Use only eagerly warmed specializations during graph capture.

- Subsystem: `attention`
- Target tree: `vllm-ascend`
- Mount class: `standalone`
- Change: +135/-1 lines across 2 file(s): `vllm_ascend/models/deepseek_v41/pto_mla_rotary_consumer_layout.py`, `vllm_ascend/models/deepseek_v41/indexer.py`
- Added symbols: `def _build_kernel`, `def rotary_out`, `def _try_rotary`, `def inplace_partial_rotary_mul`
- Status: reference stack member (`stacks/reference-128k`)

Apply: `git apply components/attention/sg_mla_rotary_consumer_layout/sg_mla_rotary_consumer_layout.patch` at the root of the pinned `vllm-ascend` tree (see BASELINE.md).
