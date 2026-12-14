# moe_aligned_expert_residual

- Subsystem: `ops`
- Kernel files: `kernel_cap.py`
- Kernel bench: 48.2 us vs reference 67.9 us (x1.4087, maxdiff 0.001953125)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
