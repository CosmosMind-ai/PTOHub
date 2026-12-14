# hbg_collective_suffix_alias

Return a view of the rank-major gather buffer for single-row decode.  With one row per rank, rank-major HCCL output is already in hidden-axis concatenation order. Multi-row batches still use the stock layout path.

- Subsystem: `distributed`
- Target tree: `vllm-ascend`
- Mount class: `standalone`
- Change: +47/-1 lines across 2 file(s): `vllm_ascend/platform.py`, `vllm_ascend/distributed/device_communicators/hbg_collective_suffix_alias.py`
- Added symbols: `class SuffixAliasNPUCommunicator`, `def all_gather`
- Kernel bench: 49.9 us vs reference 55.3 us (x1.11, maxdiff 0.0)

Apply: `git apply components/distributed/hbg_collective_suffix_alias/hbg_collective_suffix_alias.patch` at the root of the pinned `vllm-ascend` tree (see BASELINE.md).
