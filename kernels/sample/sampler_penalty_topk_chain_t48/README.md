# sampler_penalty_topk_chain_t48

- Subsystem: `sample`
- Kernel files: `kernel_cap.py`
- Kernel bench: 76.9 us vs reference 98.6 us (x1.2822, maxdiff 2.384185791015625e-07)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
