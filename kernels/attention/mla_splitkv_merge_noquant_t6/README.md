# mla_splitkv_merge_noquant_t6

- Subsystem: `attention`
- Kernel files: `kernel_cap.py`
- Kernel bench: 49.3 us vs reference 74.4 us (x1.5091, maxdiff 2.384185791015625e-07)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
