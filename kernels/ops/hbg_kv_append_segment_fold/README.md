# hbg_kv_append_segment_fold

- Subsystem: `ops`
- Kernel files: `kernel_cap.py`
- Kernel bench: 44.2 us vs reference 64.3 us (x1.4548, maxdiff 0.0)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
