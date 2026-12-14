# mla_postfold_projection_layout

- Subsystem: `attention`
- Kernel files: `kernel_cap.py`
- Kernel bench: 15.7 us vs reference 49.6 us (x3.1592, maxdiff 0.0)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
