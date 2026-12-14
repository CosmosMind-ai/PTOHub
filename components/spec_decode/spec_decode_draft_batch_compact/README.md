# spec_decode_draft_batch_compact

- Subsystem: `spec_decode`
- Target tree: `vllm-ascend`
- Mount class: `standalone`
- Change: +7/-0 lines across 1 file(s): `vllm_ascend/profiling_config.py`
- Status: reference stack member (`stacks/reference-128k`)
- Measured: 128K long-context end-to-end: +0.36%

Apply: `git apply components/spec_decode/spec_decode_draft_batch_compact/spec_decode_draft_batch_compact.patch` at the root of the pinned `vllm-ascend` tree (see BASELINE.md).
