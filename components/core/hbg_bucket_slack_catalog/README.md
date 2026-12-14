# hbg_bucket_slack_catalog

Find the best-fit request for the available token count.  An exact match skips the host-side binary search without changing bucket selection or FIFO order.

- Subsystem: `core`
- Target tree: `vllm-ascend`
- Mount class: `standalone`
- Change: +12/-1 lines across 1 file(s): `vllm_ascend/core/batch_job_aware_scheduler.py`
- Kernel bench: 65.1 us vs reference 80.5 us (x1.24, maxdiff 0.0078125)

Apply: `git apply components/core/hbg_bucket_slack_catalog/hbg_bucket_slack_catalog.patch` at the root of the pinned `vllm-ascend` tree (see BASELINE.md).
