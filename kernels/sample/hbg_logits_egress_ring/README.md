# hbg_logits_egress_ring

- Subsystem: `sample`
- Kernel files: `kernel_cap.py`
- Kernel bench: 50.3 us vs reference 75.5 us (x1.501, maxdiff 0.00048828125)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
