# hbg_engram_dense_chain

- Subsystem: `attention`
- Kernel files: `kernel_cap.py`
- Kernel bench: 183.6 us vs reference 409.6 us (x2.2309, maxdiff 0.0)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
