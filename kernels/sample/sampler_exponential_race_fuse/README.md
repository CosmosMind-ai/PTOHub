# sampler_exponential_race_fuse

- Subsystem: `sample`
- Kernel files: `kernel_cap.py`
- Kernel bench: 407.3 us vs reference 592.8 us (x1.4554, maxdiff 7.060612574605329e-07)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
