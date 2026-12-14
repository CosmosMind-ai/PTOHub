# splitkv_empty_partition_epilogue

- Subsystem: `distributed`
- Kernel files: `kernel_cap.py`
- Kernel bench: 70.8 us vs reference 143.3 us (x2.024, maxdiff 1.9816609153622267e-07)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
