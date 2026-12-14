# prefill_terminal_logits_view

- Subsystem: `sample`
- Kernel files: `kernel_cap.py`
- Kernel bench: 30.3 us vs reference 32.6 us (x1.0759, maxdiff 0.0)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
