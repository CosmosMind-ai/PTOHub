# engram_history_two_span

- Subsystem: `attention`
- Kernel files: `kernel_cap.py`
- Kernel bench: 53.3 us vs reference 403.7 us (x7.5741, maxdiff 0.0)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
