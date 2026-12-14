# engram_dense_residual_continuation

- Subsystem: `attention`
- Kernel files: `kernel_cap.py`
- Kernel bench: 50.8 us vs reference 94.6 us (x1.8622, maxdiff 0.0)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
