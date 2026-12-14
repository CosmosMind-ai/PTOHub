# hbg_logits_consumer_prune

- Subsystem: `worker`
- Target tree: `vllm-ascend`
- Mount class: `standalone`
- Change: +17/-3 lines across 1 file(s): `vllm_ascend/worker/v2/model_runner.py`
- Kernel bench: 7.9 us vs reference 41.7 us (x5.28, maxdiff 0.0)

Apply: `git apply components/worker/hbg_logits_consumer_prune/hbg_logits_consumer_prune.patch` at the root of the pinned `vllm-ascend` tree (see BASELINE.md).
