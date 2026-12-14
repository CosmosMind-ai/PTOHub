# sampler_survivor_logprob

- Subsystem: `sample`
- Kernel files: `kernel_cap.py`
- Kernel bench: 81.7 us vs reference 98.5 us (x1.2056, maxdiff 1.9073486328125e-06)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
