# splitkv_producer_abi

- Subsystem: `ops`
- Kernel files: `kernel_cap.py`
- Kernel bench: 337.6 us vs reference 365.8 us (x1.0835, maxdiff 0.0009765625)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
