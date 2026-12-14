# pto_prefill_fifo_dma_antibubble

- Subsystem: `worker`
- Target tree: `vllm-ascend`
- Mount class: `standalone`
- Change: +42/-1 lines across 1 file(s): `vllm_ascend/worker/worker.py`
- Status: reference stack member (`stacks/reference-128k`)
- Measured: 128K long-context end-to-end: +0.60%

Apply: `git apply components/worker/pto_prefill_fifo_dma_antibubble/pto_prefill_fifo_dma_antibubble.patch` at the root of the pinned `vllm-ascend` tree (see BASELINE.md).
