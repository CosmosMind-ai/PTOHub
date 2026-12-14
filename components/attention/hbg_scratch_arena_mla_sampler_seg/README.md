# hbg_scratch_arena_mla_sampler_seg

- Subsystem: `attention`
- Target tree: `vllm-ascend`
- Mount class: `on_stack` (apply on top of `stacks/reference-128k`)
- Change: +7/-4 lines across 1 file(s): `vllm_ascend/attention/pto_hbg_head_major_projection_bind.py`
- Kernel bench: 66.7 us vs reference 425.0 us (x6.37, maxdiff 0.0)

Apply: `git apply components/attention/hbg_scratch_arena_mla_sampler_seg/hbg_scratch_arena_mla_sampler_seg.patch` at the root of the pinned `vllm-ascend` tree (see BASELINE.md).
