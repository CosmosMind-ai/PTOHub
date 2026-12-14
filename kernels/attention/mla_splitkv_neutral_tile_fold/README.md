# mla_splitkv_neutral_tile_fold

- Subsystem: `attention`
- Kernel files: `kernel_cap.py`
- Kernel bench: 666.1 us vs reference 726.4 us (x1.0905, maxdiff 0.003921568859368563)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
