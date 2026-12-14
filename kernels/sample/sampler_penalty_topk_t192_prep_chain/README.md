# sampler_penalty_topk_t192_prep_chain

- Subsystem: `sample`
- Kernel files: `kernel_cap.py`
- Kernel bench: 41.2 us vs reference 55.8 us (x1.3544, maxdiff 0.0)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
