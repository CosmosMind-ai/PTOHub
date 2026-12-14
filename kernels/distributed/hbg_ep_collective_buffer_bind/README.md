# hbg_ep_collective_buffer_bind

- Subsystem: `distributed`
- Kernel files: `kernel_cap.py`
- Kernel bench: 198.4 us vs reference 208.7 us (x1.0519, maxdiff 0.0)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
