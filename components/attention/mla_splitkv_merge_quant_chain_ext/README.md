# mla_splitkv_merge_quant_chain_ext

PTO component: mla_splitkv_merge_quant_chain_ext (capture-region PTO kernel, monkey-patch module)  Production attach point: the MLA attention post-processing stage (splitkv merge + LSE normalization + row amax INT8 quantization). A single launch takes over the original three-call CANN chain.  Invariants: - no torch.npu.synchronize/.item()/D2H inside the kernel - static shapes aligned to the captur

- Subsystem: `attention`
- Target tree: `vllm-ascend`
- Mount class: `standalone`
- Change: +154/-0 lines across 2 file(s): `vllm_ascend/models/deepseek_v41/pto_mla_splitkv_merge_quant.py`, `vllm_ascend/models/deepseek_v41/vl_model.py`
- Added symbols: `def splitkv_merge_lse_quant`, `def _shape_key`, `def _fallback`, `def mla_splitkv_merge_quant_chain_ext`
- Kernel bench: 36.1 us vs reference 168.4 us (x4.66, maxdiff None)

Apply: `git apply components/attention/mla_splitkv_merge_quant_chain_ext/mla_splitkv_merge_quant_chain_ext.patch` at the root of the pinned `vllm-ascend` tree (see BASELINE.md).
