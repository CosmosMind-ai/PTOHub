# decode_swiglu_quant_epilogue_seg

- Subsystem: `distributed`
- Kernel files: `kernel_cap.py`
- Kernel bench: 43.2 us vs reference 86.7 us (x2.0069, maxdiff 0.0)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
