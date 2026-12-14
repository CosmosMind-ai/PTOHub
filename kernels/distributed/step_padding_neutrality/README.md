# step_padding_neutrality

- Subsystem: `distributed`
- Kernel files: `kernel_cap.py`
- Kernel bench: 64.9 us vs reference 69.8 us (x1.0755, maxdiff 0.015625)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
