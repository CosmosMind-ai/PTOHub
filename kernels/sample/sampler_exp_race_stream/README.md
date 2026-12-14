# sampler_exp_race_stream

- Subsystem: `sample`
- Kernel files: `kernel_cap.py`
- Kernel bench: 414.1 us vs reference 523.5 us (x1.2642, maxdiff 1.52587890625e-05)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
