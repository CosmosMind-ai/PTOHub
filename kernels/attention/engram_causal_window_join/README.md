# engram_causal_window_join

- Subsystem: `attention`
- Kernel files: `kernel_cap.py`
- Kernel bench: 77.3 us vs reference 436.7 us (x5.6494, maxdiff 0.0)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
