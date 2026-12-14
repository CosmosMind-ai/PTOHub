# moe_router_epilogue_glue

- Subsystem: `distributed`
- Kernel files: `kernel_cap.py`
- Kernel bench: 43.7 us vs reference 67.4 us (x1.5423, maxdiff 0.0)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
