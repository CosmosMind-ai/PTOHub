# attention_head_output_contract

- Subsystem: `attention`
- Kernel files: `kernel_cap.py`
- Kernel bench: 280.1 us vs reference 311.8 us (x1.1132, maxdiff 0.0)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
