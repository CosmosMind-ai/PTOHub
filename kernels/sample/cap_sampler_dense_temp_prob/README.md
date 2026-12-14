# cap_sampler_dense_temp_prob

- Subsystem: `sample`
- Kernel files: `kernel_cap.py`
- Kernel bench: 296.6 us vs reference 402.3 us (x1.3564, maxdiff 2.3632576073850942e-07)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
