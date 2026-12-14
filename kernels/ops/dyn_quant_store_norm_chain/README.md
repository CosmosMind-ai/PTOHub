# dyn_quant_store_norm_chain

- Subsystem: `ops`
- Kernel files: `kernel_cap.py`
- Kernel bench: 49.8 us vs reference 78.0 us (x1.5663, maxdiff 0.0)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
