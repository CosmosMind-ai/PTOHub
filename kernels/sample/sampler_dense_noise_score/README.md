# sampler_dense_noise_score

- Subsystem: `sample`
- Kernel files: `kernel_cap.py`
- Kernel bench: 409.1 us vs reference 453.7 us (x1.109, maxdiff 4.2471333472349215e-07)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
