# hbg_glue_scratch_arena_mla_seg_ext

- Subsystem: `attention`
- Kernel files: `kernel_cap.py`
- Kernel bench: 79.0 us vs reference 87.4 us (x1.1063, maxdiff 0.001953125)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
