# prompt_logprob_dense_normalizer

- Subsystem: `sample`
- Kernel files: `kernel_cap.py`
- Kernel bench: 200.8 us vs reference 219.5 us (x1.0931, maxdiff 2.2133241373012424e-07)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
