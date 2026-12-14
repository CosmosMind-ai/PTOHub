# hbg_attention_head_contract

- Subsystem: `attention`
- Kernel files: `kernel_cap.py`
- Kernel bench: 2344.3 us vs reference 2800.3 us (x1.1945, maxdiff 0.015625)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
