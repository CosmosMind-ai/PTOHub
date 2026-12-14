# hbg_layer_param_rebind_atomic

- Subsystem: `ops`
- Kernel files: `kernel_cap.py`
- Kernel bench: 46.1 us vs reference 81.6 us (x1.7701, maxdiff 0.0)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
