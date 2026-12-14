# sealed_ingress_deadline_order

- Subsystem: `worker`
- Target tree: `vllm-ascend`
- Mount class: `standalone`
- Change: +12/-3 lines across 1 file(s): `vllm_ascend/worker/model_runner_v1.py`
- Status: reference stack member (`stacks/reference-128k`)

Apply: `git apply components/worker/sealed_ingress_deadline_order/sealed_ingress_deadline_order.patch` at the root of the pinned `vllm-ascend` tree (see BASELINE.md).
