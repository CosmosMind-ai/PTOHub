# sampler_race_buffer_fusion

- Subsystem: `sample`
- Kernel files: `kernel_cap.py`
- Kernel bench: 410.5 us vs reference 539.2 us (x1.3135, maxdiff 6.795935973968881e-07)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
