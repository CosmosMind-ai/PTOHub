# hbg_arena_event_retire

Let the allocator retire the old workspace after current-stream work.

- Subsystem: `ops`
- Target tree: `vllm-ascend`
- Mount class: `standalone`
- Change: +26/-3 lines across 1 file(s): `vllm_ascend/compilation/acl_graph.py`
- Added symbols: `def _replace_graph_workspace`
- Kernel bench: 123.7 us vs reference 153.5 us (x1.24, maxdiff None)

Apply: `git apply components/ops/hbg_arena_event_retire/hbg_arena_event_retire.patch` at the root of the pinned `vllm-ascend` tree (see BASELINE.md).
