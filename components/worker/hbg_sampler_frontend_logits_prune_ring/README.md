# hbg_sampler_frontend_logits_prune_ring

- Subsystem: `worker`
- Target tree: `vllm-ascend`
- Mount class: `on_stack` (apply on top of `stacks/reference-128k`)
- Change: +23/-6 lines across 1 file(s): `vllm_ascend/worker/v2/pto_lmhead_sampler_alias.py`
- Kernel bench: 384.1 us vs reference 896.1 us (x2.33, maxdiff 2.980232238769531e-07)

Apply: `git apply components/worker/hbg_sampler_frontend_logits_prune_ring/hbg_sampler_frontend_logits_prune_ring.patch` at the root of the pinned `vllm-ascend` tree (see BASELINE.md).
