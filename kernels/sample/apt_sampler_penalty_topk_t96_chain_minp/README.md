# apt_sampler_penalty_topk_t96_chain_minp

- Subsystem: `sample`
- Kernel files: `kernel_cap.py`
- Kernel bench: 376.0 us vs reference 612.0 us (x1.6277, maxdiff 8.193805115297437e-06)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
