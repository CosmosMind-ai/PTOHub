# verify_dense_prob_mass_pair

- Subsystem: `spec_decode`
- Kernel files: `kernel_cap.py`
- Kernel bench: 65.8 us vs reference 109.3 us (x1.6611, maxdiff 5.960464477539063e-08)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
