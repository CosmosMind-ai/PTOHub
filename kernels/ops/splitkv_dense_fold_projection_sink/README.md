# splitkv_dense_fold_projection_sink

- Subsystem: `ops`
- Kernel files: `kernel_cap.py`
- Kernel bench: 67.0 us vs reference 81.0 us (x1.209, maxdiff 0.0002934272342827171)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
