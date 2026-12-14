# mla_splitkv_merge_lse_store_segment

- Subsystem: `attention`
- Kernel files: `kernel_cap.py`
- Kernel bench: 68.2 us vs reference 84.9 us (x1.2449, maxdiff 0.0)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
