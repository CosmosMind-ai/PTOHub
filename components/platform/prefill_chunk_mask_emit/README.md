# prefill_chunk_mask_emit

Use a prepared binding when supplied; replay itself does not run Python.

- Subsystem: `platform`
- Target tree: `vllm-ascend`
- Mount class: `standalone`
- Change: +124/-5 lines across 2 file(s): `vllm_ascend/device/pto_prefill_chunk_mask_emit.py`, `vllm_ascend/device/utils.py`
- Added symbols: `def emit_mask`, `def _kernel_for_shape`, `class PreparedDenseMask`, `def __init__`, `def emit`, `def fusion_attention_with_pto_mask`
- Kernel bench: 49.0 us vs reference 73.6 us (x1.5, maxdiff 0.0)

Apply: `git apply components/platform/prefill_chunk_mask_emit/prefill_chunk_mask_emit.patch` at the root of the pinned `vllm-ascend` tree (see BASELINE.md).
