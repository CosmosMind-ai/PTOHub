# mla_fold_projection_stride_exit

- Subsystem: `attention`
- Kernel files: `kernel_cap.py`
- Kernel bench: 51.1 us vs reference 71.9 us (x1.407, maxdiff 0.004)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
