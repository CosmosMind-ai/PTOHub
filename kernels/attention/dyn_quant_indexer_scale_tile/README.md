# dyn_quant_indexer_scale_tile

- Subsystem: `attention`
- Kernel files: `kernel_cap.py`
- Kernel bench: 44.9 us vs reference 103.7 us (x2.3096, maxdiff 0.0)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
