# mla_splitfold_projection_bridge

- Subsystem: `attention`
- Kernel files: `kernel_cap.py`
- Kernel bench: 59.9 us vs reference 70.5 us (x1.177, maxdiff 0.003597122384235263)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
