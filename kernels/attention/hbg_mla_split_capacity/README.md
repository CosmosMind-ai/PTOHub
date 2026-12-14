# hbg_mla_split_capacity

- Subsystem: `attention`
- Kernel files: `kernel_cap.py`
- Kernel bench: 60.5 us vs reference 69.7 us (x1.1521, maxdiff 4.76837158203125e-07)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
