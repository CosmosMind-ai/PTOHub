# hbg_decode_step_slab_reuse

- Subsystem: `distributed`
- Kernel files: `kernel_cap.py`
- Kernel bench: 38.6 us vs reference 56.5 us (x1.4637, maxdiff 0.0)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
