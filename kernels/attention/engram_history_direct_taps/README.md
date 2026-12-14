# engram_history_direct_taps

- Subsystem: `attention`
- Kernel files: `kernel_cap.py`
- Kernel bench: 104.7 us vs reference 149.8 us (x1.4308, maxdiff 0.0)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
