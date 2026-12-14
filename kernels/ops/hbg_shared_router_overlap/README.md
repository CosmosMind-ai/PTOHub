# hbg_shared_router_overlap

- Subsystem: `ops`
- Kernel files: `kernel_cap.py`
- Kernel bench: 221.7 us vs reference 288.7 us (x1.3022, maxdiff 0.0078125)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
