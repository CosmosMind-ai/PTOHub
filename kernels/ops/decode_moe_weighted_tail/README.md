# decode_moe_weighted_tail

- Subsystem: `ops`
- Kernel files: `kernel_cap.py`
- Kernel bench: 56.8 us vs reference 63.5 us (x1.118, maxdiff 0.0)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
