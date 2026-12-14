# mla_splitkv_merge_noquant_decode_full

- Subsystem: `attention`
- Kernel files: `kernel_cap.py`
- Kernel bench: 88.3 us vs reference 129.2 us (x1.4632, maxdiff 0.0078125)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
