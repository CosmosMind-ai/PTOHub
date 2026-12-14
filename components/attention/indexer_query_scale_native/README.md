# indexer_query_scale_native

Warm on the first eligible eager call; capture only warmed kernels.

- Subsystem: `attention`
- Target tree: `vllm-ascend`
- Mount class: `standalone`
- Change: +110/-1 lines across 2 file(s): `vllm_ascend/models/deepseek_v41/pto_indexer_query_scale_native.py`, `vllm_ascend/models/deepseek_v41/indexer.py`
- Added symbols: `def _make_kernel`, `def indexer_query_scale_native`, `def _launch`, `def _warm`, `def quantize_indexer_query_pto`
- Kernel bench: 44.8 us vs reference 63.0 us (x1.41, maxdiff 0.0)

Apply: `git apply components/attention/indexer_query_scale_native/indexer_query_scale_native.patch` at the root of the pinned `vllm-ascend` tree (see BASELINE.md).
