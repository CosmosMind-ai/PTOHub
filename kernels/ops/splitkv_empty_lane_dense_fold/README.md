# splitkv_empty_lane_dense_fold

- Subsystem: `ops`
- Kernel files: `kernel_cap.py`
- Kernel bench: 91.0 us vs reference 101.5 us (x1.1154, maxdiff 0.0022935778833925724)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
