# hbg_layer_parameter_slab_ext_dual_layer

- Subsystem: `ops`
- Kernel files: `kernel_cap.py`
- Kernel bench: 40.4 us vs reference 57.7 us (x1.4282, maxdiff 0.0)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
