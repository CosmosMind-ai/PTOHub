# pto_prefix_alignment_hysteresis__polish1

- Subsystem: `attention`
- Target tree: `vllm-ascend`
- Mount class: `standalone`
- Change: +5/-2 lines across 1 file(s): `vllm_ascend/worker/v2/attn_utils.py`
- Status: reference stack member (`stacks/reference-128k`)
- Measured: 128K long-context end-to-end: +0.46%

Apply: `git apply components/attention/pto_prefix_alignment_hysteresis__polish1/pto_prefix_alignment_hysteresis__polish1.patch` at the root of the pinned `vllm-ascend` tree (see BASELINE.md).
