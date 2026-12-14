# engram_gate_cosine_apply

- Subsystem: `attention`
- Kernel files: `kernel_cap.py`
- Kernel bench: 51.7 us vs reference 114.1 us (x2.207, maxdiff 0.00390625)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
