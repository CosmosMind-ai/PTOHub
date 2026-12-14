# hbg_mla_scale_view_contract

- Subsystem: `attention`
- Kernel files: `kernel_cap.py`
- Kernel bench: 14.1 us vs reference 107.0 us (x7.59, maxdiff 0.007874015718698502)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
