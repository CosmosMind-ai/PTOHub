# hbg_splitkv_direct_consume

- Subsystem: `ops`
- Kernel files: `kernel_cap.py`
- Kernel bench: 135.5 us vs reference 238.9 us (x1.7631, maxdiff 0.00390625)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
