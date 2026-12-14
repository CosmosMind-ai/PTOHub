# block_table_swap_slot_compact_batch

Reuse prefix views for repeated serving batch sizes.

- Subsystem: `worker`
- Target tree: `vllm`
- Mount class: `standalone`
- Change: +34/-2 lines across 1 file(s): `vllm/v1/worker/block_table.py`
- Added symbols: `class _NPUIndexBuffer`, `def copy_to_gpu`, `def _make_index_buffer`
- Status: reference stack member (`stacks/reference-128k`)
- Measured: 128K long-context end-to-end: +1.35%

Apply: `git apply components/worker/block_table_swap_slot_compact_batch/block_table_swap_slot_compact_batch.patch` at the root of the pinned `vllm` tree (see BASELINE.md).
