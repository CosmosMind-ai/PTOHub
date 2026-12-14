# hbg_step_meta_bulk_register_view

- Subsystem: `distributed`
- Target tree: `vllm-ascend`
- Mount class: `standalone`
- Change: +2/-3 lines across 1 file(s): `vllm_ascend/compilation/passes/utils/npugraph_ex_utils_check.py`
- Status: reference stack member (`stacks/reference-128k`)
- Measured: 128K long-context end-to-end: +0.46%

Apply: `git apply components/distributed/hbg_step_meta_bulk_register_view/hbg_step_meta_bulk_register_view.patch` at the root of the pinned `vllm-ascend` tree (see BASELINE.md).
