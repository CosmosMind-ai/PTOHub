# hbg_head_major_projection_bind

Record only eager-warmed PTO kernels during capture.

- Subsystem: `attention`
- Target tree: `vllm-ascend`
- Mount class: `standalone`
- Change: +78/-4 lines across 2 file(s): `vllm_ascend/attention/pto_hbg_head_major_projection_bind.py`, `vllm_ascend/attention/mla_v1.py`
- Added symbols: `def _build_kernel`, `def bind`, `def _try_bind`, `def bind_projection_output`
- Status: reference stack member (`stacks/reference-128k`)

Apply: `git apply components/attention/hbg_head_major_projection_bind/hbg_head_major_projection_bind.patch` at the root of the pinned `vllm-ascend` tree (see BASELINE.md).
