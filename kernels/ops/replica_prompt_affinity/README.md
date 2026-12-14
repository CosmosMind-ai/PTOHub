# replica_prompt_affinity

- Subsystem: `ops`
- Kernel files: `kernel_cap.py`
- Kernel bench: 50.3 us vs reference 142.9 us (x2.841, maxdiff 0.0078125)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
