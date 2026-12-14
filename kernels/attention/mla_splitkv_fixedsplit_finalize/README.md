# mla_splitkv_fixedsplit_finalize

- Subsystem: `attention`
- Kernel files: `kernel_cap.py`
- Kernel bench: 165.7 us vs reference 246.3 us (x1.4864, maxdiff 0.0016778523568063974)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
