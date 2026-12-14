# splitkv_neutral_plane_bind

- Subsystem: `ops`
- Kernel files: `kernel_cap.py`
- Kernel bench: 129.1 us vs reference 260.5 us (x2.0178, maxdiff 0.015625)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
