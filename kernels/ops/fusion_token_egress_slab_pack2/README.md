# fusion_token_egress_slab_pack2

- Subsystem: `ops`
- Kernel files: `kernel_cap.py`
- Kernel bench: 58.3 us vs reference 280.4 us (x4.8096, maxdiff 0.0)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
