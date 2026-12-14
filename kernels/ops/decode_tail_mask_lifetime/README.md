# decode_tail_mask_lifetime

- Subsystem: `ops`
- Kernel files: `kernel_cap.py`
- Kernel bench: 364.4 us vs reference 1039.0 us (x2.8513, maxdiff 0.0)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
