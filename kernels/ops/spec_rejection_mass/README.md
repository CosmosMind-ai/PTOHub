# spec_rejection_mass

- Subsystem: `ops`
- Kernel files: `kernel_cap.py`
- Kernel bench: 55.4 us vs reference 90.5 us (x1.6336, maxdiff 5.960464477539063e-08)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
