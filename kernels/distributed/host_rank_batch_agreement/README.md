# host_rank_batch_agreement

- Subsystem: `distributed`
- Kernel files: `kernel_cap.py`
- Kernel bench: 76.6 us vs reference 80.5 us (x1.0509, maxdiff 0.0078125)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
