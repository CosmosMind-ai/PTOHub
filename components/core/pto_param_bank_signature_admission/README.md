# pto_param_bank_signature_admission

- Subsystem: `core`
- Target tree: `vllm`
- Mount class: `standalone`
- Change: +33/-0 lines across 1 file(s): `vllm/v1/core/sched/scheduler.py`
- Status: reference stack member (`stacks/reference-128k`)
- Measured: 128K long-context end-to-end: +0.45%

Apply: `git apply components/core/pto_param_bank_signature_admission/pto_param_bank_signature_admission.patch` at the root of the pinned `vllm` tree (see BASELINE.md).
