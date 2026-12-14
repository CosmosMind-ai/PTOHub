# hbg_sampler_frontend_span

- Subsystem: `sample`
- Kernel files: `kernel_cap.py`
- Kernel bench: 63.6 us vs reference 80.9 us (x1.272, maxdiff 0.0)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
