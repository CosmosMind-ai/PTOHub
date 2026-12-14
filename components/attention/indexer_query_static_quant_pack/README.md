# indexer_query_static_quant_pack

Opt-in static FP16 query quantization for the V4.1 indexer.  The supplied smoke benchmark times CANN, not this PTO kernel. Enable only after checking numerical parity and captured device time on production inputs.

- Subsystem: `attention`
- Target tree: `vllm-ascend`
- Mount class: `on_stack` (apply on top of `stacks/reference-128k`)
- Change: +78/-2 lines across 2 file(s): `vllm_ascend/models/deepseek_v41/indexer.py`, `vllm_ascend/models/deepseek_v41/pto_indexer_query_static_quant_pack.py`
- Added symbols: `def _build_kernel`, `def kernel`, `def quantize_query_static`
- Runtime gate: **disabled by default**; enable with `VLLM_ASCEND_PTO_INDEXER_STATIC_QUANT_PACK=1`
- Kernel bench: 6.7 us vs reference 22.6 us (x3.37, maxdiff 0.0)

Apply: `git apply components/attention/indexer_query_static_quant_pack/indexer_query_static_quant_pack.patch` at the root of the pinned `vllm-ascend` tree (see BASELINE.md).
