# hbg_sampler_frontend_penalty_prune_pack2

- Subsystem: `sample`
- Kernel files: `kernel_cap.py`
- Kernel bench: 149.2 us vs reference 280.7 us (x1.8814, maxdiff 0.0)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
