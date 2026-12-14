# hbg_ingress_completion_prefix

- Subsystem: `worker`
- Target tree: `vllm-ascend`
- Mount class: `standalone`
- Change: +20/-1 lines across 1 file(s): `vllm_ascend/distributed/kv_transfer/kv_p2p/sfa_pd_rd2h/worker.py`
- Kernel bench: 45.5 us vs reference 75.3 us (x1.65, maxdiff 0.0)

Apply: `git apply components/worker/hbg_ingress_completion_prefix/hbg_ingress_completion_prefix.patch` at the root of the pinned `vllm-ascend` tree (see BASELINE.md).
