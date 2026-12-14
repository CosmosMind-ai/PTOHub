# engram_gate_value_blend

- Subsystem: `attention`
- Kernel files: `kernel_cap.py`
- Kernel bench: 49.6 us vs reference 55.7 us (x1.123, maxdiff 0.0)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
