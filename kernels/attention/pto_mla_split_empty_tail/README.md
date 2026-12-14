# pto_mla_split_empty_tail

- Subsystem: `attention`
- Kernel files: `kernel_cap.py`
- Kernel bench: 76.4 us vs reference 95.9 us (x1.2552, maxdiff 0.0009689922444522381)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
