# mla_lse_empty_split_bypass

- Subsystem: `attention`
- Kernel files: `kernel_cap.py`
- Kernel bench: 63.2 us vs reference 136.5 us (x2.1598, maxdiff 0.0009960159659385681)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
