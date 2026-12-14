# engram_state_bank_swap

- Subsystem: `attention`
- Kernel files: `kernel_cap.py`
- Kernel bench: 107.0 us vs reference 139.7 us (x1.3056, maxdiff 0.0)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
