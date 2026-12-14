# mla_split_epilogue_join

- Subsystem: `attention`
- Kernel files: `kernel_cap.py`
- Kernel bench: 436.3 us vs reference 721.6 us (x1.6539, maxdiff 0.00390625)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
