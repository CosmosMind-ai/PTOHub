# mla_merge_zero_partition_fold

- Subsystem: `attention`
- Kernel files: `kernel_cap.py`
- Kernel bench: 208.4 us vs reference 300.0 us (x1.4395, maxdiff 0.0014534883666783571)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
