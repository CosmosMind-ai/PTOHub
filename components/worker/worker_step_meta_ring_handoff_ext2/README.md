# worker_step_meta_ring_handoff_ext2

Attach to the live V1 batch before its first metadata submission.

- Subsystem: `worker`
- Target tree: `vllm-ascend`
- Mount class: `standalone`
- Change: +66/-0 lines across 2 file(s): `vllm_ascend/worker/worker.py`, `vllm_ascend/worker/step_meta_handoff.py`
- Added symbols: `def _cache_block_table_prefix`, `def commit_block_table`, `def install_block_table_handoff`, `def execute_model`
- Status: reference stack member (`stacks/reference-128k`)

Apply: `git apply components/worker/worker_step_meta_ring_handoff_ext2/worker_step_meta_ring_handoff_ext2.patch` at the root of the pinned `vllm-ascend` tree (see BASELINE.md).
