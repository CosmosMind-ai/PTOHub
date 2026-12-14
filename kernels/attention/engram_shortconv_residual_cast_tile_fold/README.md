# engram_shortconv_residual_cast_tile_fold

- Subsystem: `attention`
- Kernel files: `kernel_cap.py`
- Kernel bench: 91.6 us vs reference 135.9 us (x1.4836, maxdiff 0.001953125)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
