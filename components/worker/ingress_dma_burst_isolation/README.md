# ingress_dma_burst_isolation

- Subsystem: `worker`
- Target tree: `vllm-ascend`
- Mount class: `standalone`
- Change: +15/-1 lines across 1 file(s): `vllm_ascend/worker/worker.py`
- Status: reference stack member (`stacks/reference-128k`)

Apply: `git apply components/worker/ingress_dma_burst_isolation/ingress_dma_burst_isolation.patch` at the root of the pinned `vllm-ascend` tree (see BASELINE.md).
