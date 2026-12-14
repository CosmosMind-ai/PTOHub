# mla_splitkv_fixed_split_direct_merge

- Subsystem: `attention`
- Kernel files: `kernel_cap.py`
- Kernel bench: 84.9 us vs reference 122.4 us (x1.4417, maxdiff 0.00390625)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
