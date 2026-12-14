# hbg_sampler_frontend_greedy_shortcut

- Subsystem: `sample`
- Kernel files: `kernel_cap.py`
- Kernel bench: 167.8 us vs reference 392.4 us (x2.3385, maxdiff 0.0)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
