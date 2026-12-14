# chunk_attention_boundary_reuse

- Subsystem: `attention`
- Target tree: `vllm-ascend`
- Mount class: `standalone`
- Change: +6/-0 lines across 1 file(s): `vllm_ascend/device/device_op.py`
- Status: reference stack member (`stacks/reference-128k`)
- Measured: 128K long-context end-to-end: +0.42%

Apply: `git apply components/attention/chunk_attention_boundary_reuse/chunk_attention_boundary_reuse.patch` at the root of the pinned `vllm-ascend` tree (see BASELINE.md).
