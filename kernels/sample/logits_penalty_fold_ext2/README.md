# logits_penalty_fold_ext2

- Subsystem: `sample`
- Kernel files: `kernel_cap.py`
- Kernel bench: 325.5 us vs reference 484.9 us (x1.4897, maxdiff 3.814697265625e-06)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
