# indexer_query_rowcodec

Use only eager-warmed kernels in capture; fall back on dispatch errors.

- Subsystem: `attention`
- Target tree: `vllm-ascend`
- Mount class: `standalone`
- Change: +113/-1 lines across 2 file(s): `vllm_ascend/models/deepseek_v41/indexer.py`, `vllm_ascend/models/deepseek_v41/pto_indexer_query_rowcodec.py`
- Added symbols: `def _build_kernel`, `def rowcodec`, `def _launch`, `def _try_pto`, `def quantize_query_with_pto`
- Status: reference stack member (`stacks/reference-128k`)

Apply: `git apply components/attention/indexer_query_rowcodec/indexer_query_rowcodec.patch` at the root of the pinned `vllm-ascend` tree (see BASELINE.md).
