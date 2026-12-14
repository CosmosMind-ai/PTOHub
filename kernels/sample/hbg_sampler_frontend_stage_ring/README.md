# hbg_sampler_frontend_stage_ring

- Subsystem: `sample`
- Kernel files: `kernel_cap.py`
- Kernel bench: 59.5 us vs reference 110.4 us (x1.8555, maxdiff 0.0)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
