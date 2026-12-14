# mla_output_layout_projection_ingress

- Subsystem: `attention`
- Kernel files: `kernel_cap.py`
- Kernel bench: 12.5 us vs reference 17.8 us (x1.424, maxdiff 0.0)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
