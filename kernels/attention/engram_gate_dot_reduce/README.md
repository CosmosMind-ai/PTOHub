# engram_gate_dot_reduce

- Subsystem: `attention`
- Kernel files: `kernel_cap.py`
- Kernel bench: 46.2 us vs reference 63.7 us (x1.3788, maxdiff 1.1920928955078125e-07)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
