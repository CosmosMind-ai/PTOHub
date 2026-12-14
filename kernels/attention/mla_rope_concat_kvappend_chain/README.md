# mla_rope_concat_kvappend_chain

- Subsystem: `attention`
- Kernel files: `kernel_cap.py`
- Kernel bench: 57.2 us vs reference 87.3 us (x1.5262, maxdiff 0.0)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
