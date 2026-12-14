# mla_latent_norm_rope_concat2

- Subsystem: `attention`
- Kernel files: `kernel_cap.py`
- Kernel bench: 62.2 us vs reference 78.4 us (x1.2605, maxdiff 0.001953125)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
