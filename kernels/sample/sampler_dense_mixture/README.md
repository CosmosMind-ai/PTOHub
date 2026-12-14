# sampler_dense_mixture

- Subsystem: `sample`
- Kernel files: `kernel_cap.py`
- Kernel bench: 99.8 us vs reference 168.8 us (x1.6914, maxdiff 4.470348358154297e-08)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
