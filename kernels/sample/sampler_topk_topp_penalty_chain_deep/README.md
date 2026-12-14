# sampler_topk_topp_penalty_chain_deep

- Subsystem: `sample`
- Kernel files: `kernel_cap.py`
- Kernel bench: 392.0 us vs reference 656.9 us (x1.6758, maxdiff 2.3283064365386963e-10)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
