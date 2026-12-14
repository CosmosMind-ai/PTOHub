# sampler_race_score_chain

- Subsystem: `sample`
- Kernel files: `kernel_cap.py`
- Kernel bench: 425.8 us vs reference 585.7 us (x1.3755, maxdiff 3.8265866919573455e-07)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
