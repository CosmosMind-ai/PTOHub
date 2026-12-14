# mla_splitkv_lse_merge_chain_plus

- Subsystem: `attention`
- Kernel files: `kernel_cap.py`
- Kernel bench: 149.7 us vs reference 161.1 us (x1.0762, maxdiff 0.015625)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
