# hbg_optional_layer_edges

- Subsystem: `core`
- Target tree: `vllm-ascend`
- Mount class: `standalone`
- Change: +8/-0 lines across 1 file(s): `vllm_ascend/core/recompute_scheduler.py`
- Kernel bench: 53.9 us vs reference 176.3 us (x3.27, maxdiff 0.00390625)

Apply: `git apply components/core/hbg_optional_layer_edges/hbg_optional_layer_edges.patch` at the root of the pinned `vllm-ascend` tree (see BASELINE.md).
