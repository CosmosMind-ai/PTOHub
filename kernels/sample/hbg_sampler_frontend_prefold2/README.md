# hbg_sampler_frontend_prefold2

- Subsystem: `sample`
- Kernel files: `kernel_cap.py`
- Kernel bench: 196.1 us vs reference 286.5 us (x1.461, maxdiff 9.5367431640625e-07)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
