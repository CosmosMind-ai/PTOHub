# engram_shortconv_residual_ext_span

- Subsystem: `attention`
- Kernel files: `kernel_cap.py`
- Kernel bench: 56.2 us vs reference 77.3 us (x1.3754, maxdiff 0.0)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
