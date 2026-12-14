# mla_latent_norm_rotary_pair_ext_chain_ext2

PTO interleaved RoPE for projected index keys, not long-KV MLA.  The indexer already performs projection and normalization and publishes a single quantized key per token. This patch replaces only its rotary operation; the half-paired MLA kernel and its replicated outputs are not interchangeable.

- Subsystem: `attention`
- Target tree: `vllm-ascend`
- Mount class: `standalone`
- Change: +113/-1 lines across 2 file(s): `vllm_ascend/models/deepseek_v41/indexer.py`, `vllm_ascend/models/deepseek_v41/pto_indexer_key_rotary.py`
- Added symbols: `def _make_kernel`, `def rotate`, `def _pack_pairs`, `def _try_pto`, `def inplace_partial_rotary_mul`
- Kernel bench: 57.1 us vs reference 82.4 us (x1.44, maxdiff 0.0)

Apply: `git apply components/attention/mla_latent_norm_rotary_pair_ext_chain_ext2/mla_latent_norm_rotary_pair_ext_chain_ext2.patch` at the root of the pinned `vllm-ascend` tree (see BASELINE.md).
