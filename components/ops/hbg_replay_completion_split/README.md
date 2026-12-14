# hbg_replay_completion_split

- Subsystem: `ops`
- Target tree: `vllm-ascend`
- Mount class: `standalone`
- Change: +7/-1 lines across 1 file(s): `vllm_ascend/compilation/breakable_aclgraph.py`
- Kernel bench: 201.1 us vs reference 213.1 us (x1.06, maxdiff 0.0)

Apply: `git apply components/ops/hbg_replay_completion_split/hbg_replay_completion_split.patch` at the root of the pinned `vllm-ascend` tree (see BASELINE.md).
