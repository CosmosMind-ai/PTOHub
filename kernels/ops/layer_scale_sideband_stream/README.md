# layer_scale_sideband_stream

- Subsystem: `ops`
- Kernel files: `kernel_cap.py`
- Kernel bench: 1862.2 us vs reference 1989.4 us (x1.0683, maxdiff 0.0)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
