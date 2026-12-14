# hbg_terminal_projection_bind

- Subsystem: `ops`
- Kernel files: `kernel_cap.py`
- Kernel bench: 17.1 us vs reference 21.4 us (x1.2515, maxdiff 0.00390625)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
