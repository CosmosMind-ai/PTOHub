# engram_dense_gate_handoff

- Subsystem: `attention`
- Kernel files: `kernel_cap.py`
- Kernel bench: 46.5 us vs reference 177.6 us (x3.8194, maxdiff 0.0)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
