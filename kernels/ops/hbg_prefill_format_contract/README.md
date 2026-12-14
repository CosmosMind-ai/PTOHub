# hbg_prefill_format_contract

- Subsystem: `ops`
- Kernel files: `kernel_cap.py`
- Kernel bench: 772.7 us vs reference 1238.8 us (x1.6032, maxdiff 0.0)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
