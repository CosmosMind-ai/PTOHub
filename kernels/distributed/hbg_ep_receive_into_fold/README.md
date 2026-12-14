# hbg_ep_receive_into_fold

- Subsystem: `distributed`
- Kernel files: `kernel_cap.py`
- Kernel bench: 75.9 us vs reference 97.6 us (x1.2859, maxdiff 0.0)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
