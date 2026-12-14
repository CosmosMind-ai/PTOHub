# mla_rope_broadcast_elision

- Subsystem: `attention`
- Kernel files: `kernel_cap.py`
- Kernel bench: 69.1 us vs reference 73.2 us (x1.0593, maxdiff 0.015625)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
