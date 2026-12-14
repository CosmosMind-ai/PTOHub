# hbg_layer_param_fence_prebatch_mla_ext

Size BF16 inputs and FP32 buffers without constructing tensors.

- Subsystem: `attention`
- Target tree: `vllm-ascend`
- Mount class: `standalone`
- Change: +20/-1 lines across 2 file(s): `vllm_ascend/worker/model_runner_v1.py`, `vllm_ascend/_param_slab.py`
- Added symbols: `def get_dtype_size`
- Kernel bench: 377.5 us vs reference 498.8 us (x1.32, maxdiff 0.0)

Apply: `git apply components/attention/hbg_layer_param_fence_prebatch_mla_ext/hbg_layer_param_fence_prebatch_mla_ext.patch` at the root of the pinned `vllm-ascend` tree (see BASELINE.md).
