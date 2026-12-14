# mla_lse_merge_empty_tail

- Subsystem: `attention`
- Kernel files: `kernel_cap.py`
- Kernel bench: 96.7 us vs reference 209.8 us (x2.17, maxdiff 0.0)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
