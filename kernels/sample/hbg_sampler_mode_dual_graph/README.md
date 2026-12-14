# hbg_sampler_mode_dual_graph

- Subsystem: `sample`
- Kernel files: `kernel_cap.py`
- Kernel bench: 21.1 us vs reference 50.7 us (x2.4028, maxdiff 0.0)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
