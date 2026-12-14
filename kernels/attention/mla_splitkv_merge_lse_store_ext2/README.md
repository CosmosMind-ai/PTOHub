# mla_splitkv_merge_lse_store_ext2

- Subsystem: `attention`
- Kernel files: `kernel_cap.py`
- Kernel bench: 104.4 us vs reference 138.0 us (x1.3218, maxdiff 0.0078125)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
