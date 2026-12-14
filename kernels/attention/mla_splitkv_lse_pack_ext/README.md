# mla_splitkv_lse_pack_ext

- Subsystem: `attention`
- Kernel files: `kernel_cap.py`
- Kernel bench: 94.0 us vs reference 178.2 us (x1.8957, maxdiff 0.00390625)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
