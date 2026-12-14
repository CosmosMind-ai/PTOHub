# hbg_residual_copy_elision

- Subsystem: `ops`
- Kernel files: `kernel_cap.py`
- Kernel bench: 181.3 us vs reference 382.4 us (x2.1092, maxdiff 0.0)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
