# Changelog

## 0.1.0 (2026-12-15)

First public review build.

- 182 PTO kernel components (`kernels/`): every one correctness-validated with a measured speedup against the production CANN operator sequence at identical shapes; raw harness output shipped per component
- 78 serving patch components (`components/`): every patch `git apply`-verified on the pinned base trees; 30 carry measured 128K long-context end-to-end results
- `stacks/reference-128k/`: the tested 128K reference configuration (50 members), reproducing the measured tree byte-for-byte
- `pto-hub` CLI: bootstrap / list / install / stack / verify
- `benchmarks/cap_bench_lib.py`: the capture-era bench library used by the kernel components
