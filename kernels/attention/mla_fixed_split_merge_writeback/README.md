# mla_fixed_split_merge_writeback

- Subsystem: `attention`
- Kernel files: `kernel_cap.py`
- Kernel bench: 99.0 us vs reference 113.2 us (x1.1434, maxdiff 0.00390625)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
