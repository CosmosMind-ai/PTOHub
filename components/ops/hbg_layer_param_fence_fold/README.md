# hbg_layer_param_fence_fold

Build the dense SWA layer table without sorting or reparsing names.

- Subsystem: `ops`
- Target tree: `vllm-ascend`
- Mount class: `standalone`
- Change: +22/-2 lines across 1 file(s): `vllm_ascend/core/deepseek_v41.py`
- Added symbols: `def _ordered_swa_resources`
- Kernel bench: 47.8 us vs reference 182.4 us (x3.82, maxdiff 0.0)

Apply: `git apply components/ops/hbg_layer_param_fence_fold/hbg_layer_param_fence_fold.patch` at the root of the pinned `vllm-ascend` tree (see BASELINE.md).
