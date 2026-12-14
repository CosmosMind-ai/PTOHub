# pto_mla_splitkv_tile_local_identity

- Subsystem: `attention`
- Kernel files: `kernel_cap.py`
- Kernel bench: 93.0 us vs reference 172.9 us (x1.86, maxdiff 0.007194244768470526)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
