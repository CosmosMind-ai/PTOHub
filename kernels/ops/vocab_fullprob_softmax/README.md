# vocab_fullprob_softmax

- Subsystem: `ops`
- Kernel files: `kernel_cap.py`
- Kernel bench: 188.8 us vs reference 228.5 us (x1.2103, maxdiff 3.5762786865234375e-07)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
