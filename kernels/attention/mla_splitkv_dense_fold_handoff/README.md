# mla_splitkv_dense_fold_handoff

- Subsystem: `attention`
- Kernel files: `kernel_cap.py`
- Kernel bench: 166.4 us vs reference 351.9 us (x2.1148, maxdiff 0.0078125)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
