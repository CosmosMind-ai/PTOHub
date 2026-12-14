# mla_fold_contiguous_proj_bridge

- Subsystem: `attention`
- Kernel files: `kernel_cap.py`
- Kernel bench: 78.0 us vs reference 85.5 us (x1.0962, maxdiff 0.00390625)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
