# splitkv_epilogue_output_handoff

- Subsystem: `distributed`
- Kernel files: `kernel_cap.py`
- Kernel bench: 17.2 us vs reference 22.3 us (x1.2965, maxdiff 0.0)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
