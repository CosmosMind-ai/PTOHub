# sampler_expnoise_score_tile

- Subsystem: `sample`
- Kernel files: `kernel_cap.py`
- Kernel bench: 361.5 us vs reference 460.1 us (x1.2728, maxdiff 4.2471333472349215e-07)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
