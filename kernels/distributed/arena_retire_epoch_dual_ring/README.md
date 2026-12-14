# arena_retire_epoch_dual_ring

- Subsystem: `distributed`
- Kernel files: `kernel_cap.py`
- Kernel bench: 87.7 us vs reference 150.0 us (x1.7104, maxdiff 0.0)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
