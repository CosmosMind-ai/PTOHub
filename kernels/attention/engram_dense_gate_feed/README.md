# engram_dense_gate_feed

- Subsystem: `attention`
- Kernel files: `kernel_cap.py`
- Kernel bench: 80.0 us vs reference 97.2 us (x1.215, maxdiff 0.0)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
