# hbg_glue_scratch_arena_mla_seg

- Subsystem: `attention`
- Kernel files: `kernel_cap.py`
- Kernel bench: 51.1 us vs reference 203.4 us (x3.9804, maxdiff 1.9073486328125e-06)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
