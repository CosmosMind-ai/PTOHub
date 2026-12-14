# shortconv_reset_boundary

- Subsystem: `ops`
- Kernel files: `kernel_cap.py`
- Kernel bench: 46.9 us vs reference 54.2 us (x1.1557, maxdiff 0.0)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
