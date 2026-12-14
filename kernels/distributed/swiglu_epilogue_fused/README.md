# swiglu_epilogue_fused

- Subsystem: `distributed`
- Kernel files: `kernel_cap.py`
- Kernel bench: 44.5 us vs reference 51.4 us (x1.1551, maxdiff 0.0)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
