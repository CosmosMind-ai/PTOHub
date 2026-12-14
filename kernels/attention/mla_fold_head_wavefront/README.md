# mla_fold_head_wavefront

- Subsystem: `attention`
- Kernel files: `kernel_cap.py`
- Kernel bench: 300.1 us vs reference 368.6 us (x1.2283, maxdiff 0.0009765625)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
