# engram_gate_conv_seed

- Subsystem: `attention`
- Kernel files: `kernel_cap.py`
- Kernel bench: 197.5 us vs reference 439.9 us (x2.2273, maxdiff 0.0)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
