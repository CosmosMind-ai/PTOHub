# sampler_tempered_race_weights

- Subsystem: `sample`
- Kernel files: `kernel_cap.py`
- Kernel bench: 125.7 us vs reference 272.3 us (x2.1663, maxdiff 5.042770112595463e-07)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
