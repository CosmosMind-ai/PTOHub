# pto_prefill_embed_double_stage

- Subsystem: `ops`
- Kernel files: `kernel_cap.py`
- Kernel bench: 30.4 us vs reference 36.7 us (x1.2072, maxdiff 0.0)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
