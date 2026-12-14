# splitkv_partition_bounds

- Subsystem: `ops`
- Kernel files: `kernel_cap.py`
- Kernel bench: 39.3 us vs reference 71.8 us (x1.827, maxdiff 0.0)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
