# engram_shortconv_channel_cast_fuse

- Subsystem: `attention`
- Kernel files: `kernel_cap.py`
- Kernel bench: 55.5 us vs reference 82.3 us (x1.4829, maxdiff 0.0)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
