# spec_proposer_active_cohort

- Subsystem: `ops`
- Kernel files: `kernel_cap.py`
- Kernel bench: 43.0 us vs reference 54.3 us (x1.2628, maxdiff 0.0)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
