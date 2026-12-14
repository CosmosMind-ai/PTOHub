# prefill_terminal_norm_slice

- Subsystem: `ops`
- Kernel files: `kernel_cap.py`
- Kernel bench: 41.1 us vs reference 122.2 us (x2.9732, maxdiff 0.0)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
