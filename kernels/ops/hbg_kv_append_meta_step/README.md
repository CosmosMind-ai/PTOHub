# hbg_kv_append_meta_step

- Subsystem: `ops`
- Kernel files: `kernel_cap.py`
- Kernel bench: 53.3 us vs reference 348.5 us (x6.5385, maxdiff 0.0)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
