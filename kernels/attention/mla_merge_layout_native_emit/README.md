# mla_merge_layout_native_emit

- Subsystem: `attention`
- Kernel files: `kernel_cap.py`
- Kernel bench: 109.7 us vs reference 124.4 us (x1.134, maxdiff 0.0008116883116883117)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
