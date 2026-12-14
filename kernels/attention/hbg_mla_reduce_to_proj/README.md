# hbg_mla_reduce_to_proj

- Subsystem: `attention`
- Kernel files: `kernel_cap.py`
- Kernel bench: 931.8 us vs reference 1106.6 us (x1.1876, maxdiff 0.0078125)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
