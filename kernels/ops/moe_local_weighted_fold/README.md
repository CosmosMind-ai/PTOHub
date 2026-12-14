# moe_local_weighted_fold

- Subsystem: `ops`
- Kernel files: `kernel_cap.py`
- Kernel bench: 50.1 us vs reference 56.5 us (x1.1277, maxdiff 0.000244140625)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
