# mla_split_merge_projection_feed

- Subsystem: `attention`
- Kernel files: `kernel_cap.py`
- Kernel bench: 58.8 us vs reference 84.4 us (x1.4354, maxdiff 0.000668449210934341)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
