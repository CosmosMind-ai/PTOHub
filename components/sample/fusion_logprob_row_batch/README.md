# fusion_logprob_row_batch

- Subsystem: `sample`
- Target tree: `vllm-ascend`
- Mount class: `standalone`
- Change: +14/-7 lines across 1 file(s): `vllm_ascend/compilation/passes/qknorm_rope_fusion_pass.py`
- Kernel bench: 192.7 us vs reference 308.4 us (x1.6, maxdiff None)

Apply: `git apply components/sample/fusion_logprob_row_batch/fusion_logprob_row_batch.patch` at the root of the pinned `vllm-ascend` tree (see BASELINE.md).
