# hbg_scratch_arena_sampler_seg_ext

- Subsystem: `sample`
- Kernel files: `kernel_cap.py`
- Kernel bench: 85.3 us vs reference 107.1 us (x1.2556, maxdiff 4.172325134277344e-07)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
