# arena_retire_epoch_ext_batch

- Subsystem: `distributed`
- Kernel files: `kernel_cap.py`
- Kernel bench: 38.6 us vs reference 59.2 us (x1.5337, maxdiff 1.1920928955078125e-07)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
