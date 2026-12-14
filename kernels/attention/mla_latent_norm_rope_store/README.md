# mla_latent_norm_rope_store

- Subsystem: `attention`
- Kernel files: `kernel_cap.py`
- Kernel bench: 62.2 us vs reference 66.9 us (x1.0756, maxdiff 0.001953125)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
