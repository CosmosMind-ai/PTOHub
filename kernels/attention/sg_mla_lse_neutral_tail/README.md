# sg_mla_lse_neutral_tail

- Subsystem: `attention`
- Kernel files: `kernel_cap.py`
- Kernel bench: 168.6 us vs reference 208.2 us (x1.23, maxdiff 0.0009765625)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
