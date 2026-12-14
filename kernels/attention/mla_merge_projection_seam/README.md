# mla_merge_projection_seam

- Subsystem: `attention`
- Kernel files: `kernel_cap.py`
- Kernel bench: 78.1 us vs reference 104.9 us (x1.3431, maxdiff 0.0078125)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
