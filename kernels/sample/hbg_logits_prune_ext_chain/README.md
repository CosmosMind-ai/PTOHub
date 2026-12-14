# hbg_logits_prune_ext_chain

- Subsystem: `sample`
- Kernel files: `kernel_cap.py`
- Kernel bench: 365.4 us vs reference 730.6 us (x1.9995, maxdiff 0.0)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
