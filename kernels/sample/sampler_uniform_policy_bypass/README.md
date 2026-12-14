# sampler_uniform_policy_bypass

- Subsystem: `sample`
- Kernel files: `kernel_cap.py`
- Kernel bench: 1628.3 us vs reference 1766.8 us (x1.0851, maxdiff 0.0)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
