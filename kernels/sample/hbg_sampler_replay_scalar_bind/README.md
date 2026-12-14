# hbg_sampler_replay_scalar_bind

- Subsystem: `sample`
- Kernel files: `kernel_cap.py`
- Kernel bench: 111.1 us vs reference 277.5 us (x2.4977, maxdiff 0.0)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
