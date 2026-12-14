# hbg_sampler_step_frontend_chain

- Subsystem: `sample`
- Kernel files: `kernel_cap.py`
- Kernel bench: 46.4 us vs reference 99.0 us (x2.1336, maxdiff 0.0)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
