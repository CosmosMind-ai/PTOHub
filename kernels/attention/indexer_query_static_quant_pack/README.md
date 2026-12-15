# indexer_query_static_quant_pack

- Subsystem: `attention`
- Kernel files: `kernel_cap.py`
- Kernel bench: 6.7 us vs reference 22.6 us (x3.3731, maxdiff 0.0)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
