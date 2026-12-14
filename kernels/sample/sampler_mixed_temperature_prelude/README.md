# sampler_mixed_temperature_prelude

- Subsystem: `sample`
- Kernel files: `kernel_cap.py`
- Kernel bench: 67.1 us vs reference 99.9 us (x1.4888, maxdiff 0.0)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
