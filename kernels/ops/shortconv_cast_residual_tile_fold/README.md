# shortconv_cast_residual_tile_fold

- Subsystem: `ops`
- Kernel files: `kernel_cap.py`
- Kernel bench: 62.6 us vs reference 66.9 us (x1.0687, maxdiff 0.0)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
