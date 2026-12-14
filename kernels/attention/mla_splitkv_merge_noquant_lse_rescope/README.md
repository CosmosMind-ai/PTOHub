# mla_splitkv_merge_noquant_lse_rescope

- Subsystem: `attention`
- Kernel files: `kernel_cap.py`
- Kernel bench: 69.2 us vs reference 80.2 us (x1.159, maxdiff 0.000244140625)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
