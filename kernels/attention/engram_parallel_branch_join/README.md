# engram_parallel_branch_join

- Subsystem: `attention`
- Kernel files: `kernel_cap.py`
- Kernel bench: 1199.9 us vs reference 1640.4 us (x1.3671, maxdiff 0.015625)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
