# hbg_sampler_frontend_arg_pack_static

- Subsystem: `sample`
- Kernel files: `kernel_cap.py`
- Kernel bench: 42.6 us vs reference 88.1 us (x2.0681, maxdiff 0.0)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
