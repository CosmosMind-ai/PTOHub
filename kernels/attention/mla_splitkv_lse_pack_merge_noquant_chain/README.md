# mla_splitkv_lse_pack_merge_noquant_chain

- Subsystem: `attention`
- Kernel files: `kernel_cap.py`
- Kernel bench: 58.2 us vs reference 74.1 us (x1.2732, maxdiff 0.007760763168334961)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
