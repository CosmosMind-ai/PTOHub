# mla_q_latent_norm_pack

Native-only dispatch for post-RoPE indexer K quantization.  The supplied capture benchmark covers the Q-A output to Q-B GEMM input segment, not this K-cache write path. Its RMSNorm and scale ABI cannot be substituted here. Enabling PTO requires the complete JIT kernel and its eager preparation ABI, plus either the actual Q-A-to-Q-B call site or a separately validated post-RoPE K quantization kerne

- Subsystem: `attention`
- Target tree: `vllm-ascend`
- Mount class: `standalone`
- Change: +18/-3 lines across 2 file(s): `vllm_ascend/models/deepseek_v41/_indexer_key_quant.py`, `vllm_ascend/models/deepseek_v41/indexer.py`
- Added symbols: `def quantize_indexer_key`
- Kernel bench: 45.0 us vs reference 58.5 us (x1.3, maxdiff 0.0)

Apply: `git apply components/attention/mla_q_latent_norm_pack/mla_q_latent_norm_pack.patch` at the root of the pinned `vllm-ascend` tree (see BASELINE.md).
