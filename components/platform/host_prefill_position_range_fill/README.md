# host_prefill_position_range_fill

- Subsystem: `platform`
- Target tree: `vllm-ascend`
- Mount class: `standalone`
- Change: +9/-2 lines across 1 file(s): `vllm_ascend/compilation/breakable_aclgraph.py`
- Kernel bench: 37.5 us vs reference 39.3 us (x1.05, maxdiff 0.0)

Apply: `git apply components/platform/host_prefill_position_range_fill/host_prefill_position_range_fill.patch` at the root of the pinned `vllm-ascend` tree (see BASELINE.md).
