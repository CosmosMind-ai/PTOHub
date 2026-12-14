# hbg_layer_param_slab_chain_ext_decode

- Subsystem: `ops`
- Kernel files: `kernel_cap.py`
- Kernel bench: 85.0 us vs reference 91.9 us (x1.0812, maxdiff 0.0)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
