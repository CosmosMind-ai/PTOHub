# hbg_step_field_materialize

- Subsystem: `core`
- Target tree: `vllm-ascend`
- Mount class: `standalone`
- Change: +10/-3 lines across 1 file(s): `vllm_ascend/core/dyntra_lb_scheduler.py`
- Status: reference stack member (`stacks/reference-128k`)
- Measured: 128K long-context end-to-end: +0.42%

Apply: `git apply components/core/hbg_step_field_materialize/hbg_step_field_materialize.patch` at the root of the pinned `vllm-ascend` tree (see BASELINE.md).
