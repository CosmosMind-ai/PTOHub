# splitkv_fold_to_projection

Warm up with same-tier eager calls; unwarmed tiers at capture time take the original path.

- Subsystem: `ops`
- Target tree: `vllm-ascend`
- Mount class: `standalone`
- Change: +104/-0 lines across 1 file(s): `vllm_ascend/ops/splitkv_fold_to_projection.py`
- Added symbols: `def _make_kernel`, `def fold_to_projection`, `def fold_or_fallback`, `def _try_fold`
- Kernel bench: 124.2 us vs reference 164.9 us (x1.33, maxdiff 0.00390625)

Apply: `git apply components/ops/splitkv_fold_to_projection/splitkv_fold_to_projection.patch` at the root of the pinned `vllm-ascend` tree (see BASELINE.md).
