# hbg_idle_state_retention

- Subsystem: `ops`
- Kernel files: `kernel_cap.py`
- Kernel bench: 93.4 us vs reference 100.0 us (x1.0707, maxdiff 0.0)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
