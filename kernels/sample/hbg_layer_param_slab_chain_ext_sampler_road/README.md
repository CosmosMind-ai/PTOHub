# hbg_layer_param_slab_chain_ext_sampler_road

- Subsystem: `sample`
- Kernel files: `kernel_cap.py`
- Kernel bench: 235.4 us vs reference 1035.9 us (x4.4006, maxdiff 0.0)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
