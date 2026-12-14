# graph_input_dma_fence

Use a warmed PTO launch, or preserve the original norm.

- Subsystem: `platform`
- Target tree: `vllm-ascend`
- Mount class: `standalone`
- Change: +102/-1 lines across 2 file(s): `vllm_ascend/models/deepseek_v41/pto_graph_input_dma_fence.py`, `vllm_ascend/models/deepseek_v41/compressor.py`
- Added symbols: `def _make_prepare`, `def prepare`, `def _eligible`, `def _try_prepare`, `def normalize_pooled`
- Runtime gate: **disabled by default**; enable with `V41_PTO_GRAPH_INPUT_DMA_FENCE=1`
- Status: reference stack member (`stacks/reference-128k`)

Apply: `git apply components/platform/graph_input_dma_fence/graph_input_dma_fence.patch` at the root of the pinned `vllm-ascend` tree (see BASELINE.md).
