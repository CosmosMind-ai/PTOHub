# sampler_race_ephemeral_prob

- Subsystem: `sample`
- Kernel files: `kernel_cap.py`
- Kernel bench: 382.5 us vs reference 437.3 us (x1.1433, maxdiff 2.430822121368692e-07)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
