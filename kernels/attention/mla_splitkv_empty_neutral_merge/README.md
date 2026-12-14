# mla_splitkv_empty_neutral_merge

- Subsystem: `attention`
- Kernel files: `kernel_cap.py`
- Kernel bench: 112.4 us vs reference 158.0 us (x1.4057, maxdiff 0.0019920319318771362)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
