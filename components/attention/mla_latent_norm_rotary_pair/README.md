# mla_latent_norm_rotary_pair

Preserve the indexer's in-place interleaved CANN operation.

- Subsystem: `attention`
- Target tree: `vllm-ascend`
- Mount class: `standalone`
- Change: +123/-1 lines across 2 file(s): `vllm_ascend/models/deepseek_v41/pto_mla_latent_norm_rotary_pair.py`, `vllm_ascend/models/deepseek_v41/indexer.py`
- Added symbols: `def _build`, `def kernel`, `def _launch`, `def latent_norm_rotary_pair`, `def indexer_interleaved_rotary_`
- Kernel bench: 45.9 us vs reference 209.3 us (x4.56, maxdiff 0.0)

Apply: `git apply components/attention/mla_latent_norm_rotary_pair/mla_latent_norm_rotary_pair.patch` at the root of the pinned `vllm-ascend` tree (see BASELINE.md).
