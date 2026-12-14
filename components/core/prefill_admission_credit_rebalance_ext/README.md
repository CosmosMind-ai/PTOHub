# prefill_admission_credit_rebalance_ext

PTO kernel wrapper: prefill admission + credit rebalance + chunk split.  Host-side serving path (prefill admission) runs ~84us/step on CANN (python loop + many small kernels). This module folds the three phases (admission bitmap, DRR credit allocation, chunk length/offset) into a single NPU launch that is capturable by NPUGraph.  Static shapes follow the capture tier (N=192). All launches compiled

- Subsystem: `core`
- Target tree: `vllm-ascend`
- Mount class: `standalone`
- Change: +154/-0 lines across 1 file(s): `vllm_ascend/models/deepseek_v41/pto_prefill_admission_credit.py`
- Added symbols: `def _admit_credit_chunk_kernel`, `class _ShapeCache`, `def __init__`, `def get`, `def _fallback`, `def admit_credit_chunk`
- Status: reference stack member (`stacks/reference-128k`)

Apply: `git apply components/core/prefill_admission_credit_rebalance_ext/prefill_admission_credit_rebalance_ext.patch` at the root of the pinned `vllm-ascend` tree (see BASELINE.md).
