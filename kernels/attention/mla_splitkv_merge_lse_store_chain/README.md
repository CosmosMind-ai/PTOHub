# mla_splitkv_merge_lse_store_chain

- Subsystem: `attention`
- Kernel files: `kernel_cap.py`
- Kernel bench: 47.6 us vs reference 106.0 us (x2.2269, maxdiff 4.76837158203125e-07)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
