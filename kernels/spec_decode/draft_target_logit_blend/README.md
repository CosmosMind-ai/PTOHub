# draft_target_logit_blend

- Subsystem: `spec_decode`
- Kernel files: `kernel_cap.py`
- Kernel bench: 124.1 us vs reference 285.3 us (x2.299, maxdiff 5.960464477539063e-08)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
