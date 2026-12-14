# hbg_layer_slab_prefetch_window2

- Subsystem: `ops`
- Kernel files: `kernel_cap.py`
- Kernel bench: 64.3 us vs reference 68.9 us (x1.0715, maxdiff 0.00048804283142089844)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
