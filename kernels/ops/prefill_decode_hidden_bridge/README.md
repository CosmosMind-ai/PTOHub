# prefill_decode_hidden_bridge

- Subsystem: `ops`
- Kernel files: `kernel_cap.py`
- Kernel bench: 40.1 us vs reference 56.2 us (x1.4015, maxdiff 0.0)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
