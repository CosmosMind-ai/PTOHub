# ep_payload_abi_bridge

- Subsystem: `distributed`
- Kernel files: `kernel_cap.py`
- Kernel bench: 123.9 us vs reference 133.2 us (x1.0751, maxdiff 0.0078125)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
