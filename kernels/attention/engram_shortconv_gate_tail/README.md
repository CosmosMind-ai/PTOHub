# engram_shortconv_gate_tail

- Subsystem: `attention`
- Kernel files: `kernel_cap.py`
- Kernel bench: 66.7 us vs reference 114.3 us (x1.7136, maxdiff 0.001953125)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
