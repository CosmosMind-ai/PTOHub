# engram_shortconv_state_chain_ext

- Subsystem: `attention`
- Kernel files: `kernel_cap.py`
- Kernel bench: 93.0 us vs reference 98.4 us (x1.0581, maxdiff 0.0)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
