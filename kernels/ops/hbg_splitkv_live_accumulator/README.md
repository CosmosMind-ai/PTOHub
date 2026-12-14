# hbg_splitkv_live_accumulator

- Subsystem: `ops`
- Kernel files: `kernel_cap.py`
- Kernel bench: 125.4 us vs reference 154.5 us (x1.2321, maxdiff 2.384185791015625e-07)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
