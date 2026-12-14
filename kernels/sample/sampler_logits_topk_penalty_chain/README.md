# sampler_logits_topk_penalty_chain

- Subsystem: `sample`
- Kernel files: `kernel_cap.py`
- Kernel bench: 194.7 us vs reference 263.4 us (x1.3529, maxdiff 1.9073486328125e-06)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
