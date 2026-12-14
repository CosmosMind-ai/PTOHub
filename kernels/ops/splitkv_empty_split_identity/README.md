# splitkv_empty_split_identity

- Subsystem: `ops`
- Kernel files: `kernel_cap.py`
- Kernel bench: 174.8 us vs reference 262.1 us (x1.4994, maxdiff 0.0)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
