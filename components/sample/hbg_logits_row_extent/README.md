# hbg_logits_row_extent

Select a worker-bound FULL_DECODE_ONLY replay before launch.  The selector must use the scheduler's host-side live-row count and return None unless the current invocation matches a captured graph. The worker owns the graph and its input/output bindings. It may publish a selector only after verifying the probability hook in the replay trace and passing the cap benchmark gate. The replay must preser

- Subsystem: `sample`
- Target tree: `vllm`
- Mount class: `standalone`
- Change: +47/-0 lines across 1 file(s): `vllm/v1/sample/ops/topk_topp_sampler.py`
- Added symbols: `def _with_hbg_logits_replay`, `def forward`
- Kernel bench: 65.8 us vs reference 209.5 us (x3.18, maxdiff 1.0728836059570312e-06)

Apply: `git apply components/sample/hbg_logits_row_extent/hbg_logits_row_extent.patch` at the root of the pinned `vllm` tree (see BASELINE.md).
