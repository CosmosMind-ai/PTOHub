# hbg_layer_param_fence_batch

- Subsystem: `ops`
- Kernel files: `kernel_cap.py`
- Kernel bench: 42.8 us vs reference 96.6 us (x2.257, maxdiff 0.0)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
