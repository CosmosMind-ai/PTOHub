# engram_gate_residual_ingest

- Subsystem: `attention`
- Kernel files: `kernel_cap.py`
- Kernel bench: 47.0 us vs reference 60.8 us (x1.2936, maxdiff 6.103515625e-05)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
