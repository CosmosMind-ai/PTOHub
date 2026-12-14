# mla_splitkv_strided_stats_ingest

- Subsystem: `attention`
- Kernel files: `kernel_cap.py`
- Kernel bench: 68.3 us vs reference 111.0 us (x1.6252, maxdiff 1.9341524283907014e-07)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
