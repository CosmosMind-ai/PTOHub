# engram_shortconv_residual

- Subsystem: `attention`
- Kernel files: `kernel_cap.py`
- Kernel bench: 48.9 us vs reference 524.5 us (x10.726, maxdiff 0.0)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
