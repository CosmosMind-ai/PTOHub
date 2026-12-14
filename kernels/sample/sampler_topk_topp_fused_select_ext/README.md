# sampler_topk_topp_fused_select_ext

- Subsystem: `sample`
- Kernel files: `kernel_cap.py`
- Kernel bench: 283.5 us vs reference 485.9 us (x1.7139, maxdiff 4.76837158203125e-07)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
