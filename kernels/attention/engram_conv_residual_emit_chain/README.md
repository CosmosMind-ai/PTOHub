# engram_conv_residual_emit_chain

- Subsystem: `attention`
- Kernel files: `kernel_cap.py`
- Kernel bench: 47.3 us vs reference 50.2 us (x1.0613, maxdiff 4.76837158203125e-07)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
