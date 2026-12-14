# pto_cancel_credit_refund

- Subsystem: `ops`
- Kernel files: `kernel_cap.py`
- Kernel bench: 44.3 us vs reference 46.7 us (x1.0542, maxdiff 0.0)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
