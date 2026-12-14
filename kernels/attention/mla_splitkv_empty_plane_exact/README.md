# mla_splitkv_empty_plane_exact

- Subsystem: `attention`
- Kernel files: `kernel_cap.py`
- Kernel bench: 50.2 us vs reference 94.5 us (x1.8825, maxdiff 0.0)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
