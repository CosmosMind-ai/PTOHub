# decode_branch_fork_join

- Subsystem: `ops`
- Kernel files: `kernel_cap.py`
- Kernel bench: 237.6 us vs reference 281.9 us (x1.1864, maxdiff 0.0)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
