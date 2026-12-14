# hbg_mailbox_empty_commit

Skip a redundant compile-mode write during device initialization.

- Subsystem: `worker`
- Target tree: `vllm-ascend`
- Mount class: `standalone`
- Change: +11/-1 lines across 1 file(s): `vllm_ascend/_310p/worker_310p.py`
- Added symbols: `def _ensure_non_jit_compile_mode`
- Kernel bench: 7.3 us vs reference 18.0 us (x2.47, maxdiff 0.0078125)

Apply: `git apply components/worker/hbg_mailbox_empty_commit/hbg_mailbox_empty_commit.patch` at the root of the pinned `vllm-ascend` tree (see BASELINE.md).
