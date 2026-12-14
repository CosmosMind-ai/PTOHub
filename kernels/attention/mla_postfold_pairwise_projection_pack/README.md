# mla_postfold_pairwise_projection_pack

- Subsystem: `attention`
- Kernel files: `kernel_cap.py`
- Kernel bench: 27.4 us vs reference 44.5 us (x1.6241, maxdiff 0.0)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
