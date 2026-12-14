# fusion_shortconv_tail_overlay_join

- Subsystem: `ops`
- Kernel files: `kernel_cap.py`
- Kernel bench: 55.4 us vs reference 65.7 us (x1.1859, maxdiff 0.0)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
