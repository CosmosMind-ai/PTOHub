# mla_splitkv_merge_lse_store_pack

- Subsystem: `attention`
- Kernel files: `kernel_cap.py`
- Kernel bench: 94.3 us vs reference 290.9 us (x3.0848, maxdiff 0.001953125)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
