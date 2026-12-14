# mla_norm_rope_kvstore_seg

- Subsystem: `attention`
- Kernel files: `kernel_cap.py`
- Kernel bench: 49.9 us vs reference 264.0 us (x5.2906, maxdiff 0.015625)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
