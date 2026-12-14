# mla_latent_norm_rotary_pair_ext_chain

PTO specialization for the indexer's source-owned K rotation.  This call site has projected, normalized K but no Q or latent RMSNorm weight. Only the K branch is hooked here; the benchmark's fused chain is not used.

- Subsystem: `attention`
- Target tree: `vllm-ascend`
- Mount class: `standalone`
- Change: +111/-1 lines across 2 file(s): `vllm_ascend/models/deepseek_v41/pto_indexer_rotary.py`, `vllm_ascend/models/deepseek_v41/indexer.py`
- Added symbols: `def _build_kernel`, `def kernel`, `def partial_rotary_mul`, `def _try_pto`
- Status: reference stack member (`stacks/reference-128k`)

Apply: `git apply components/attention/mla_latent_norm_rotary_pair_ext_chain/mla_latent_norm_rotary_pair_ext_chain.patch` at the root of the pinned `vllm-ascend` tree (see BASELINE.md).
