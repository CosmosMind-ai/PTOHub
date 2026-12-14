# hbg_scratch_arena_mla_swiglu_dual

- Subsystem: `attention`
- Kernel files: `kernel_cap.py`
- Kernel bench: 43.8 us vs reference 61.2 us (x1.3973, maxdiff 3.814697265625e-06)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
