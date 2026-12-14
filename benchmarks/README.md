# Benchmarks · Component-Level Protocol

How the numbers in each component's `BENCH.json` are produced:

- **Baseline**: component-level latency of the CANN eager implementation at identical input shapes (`cann_baseline_us`)
- **PTO side**: component-level latency of the PTO implementation (`pto_us`)
- **Metric**: `speedup_vs_cann = cann_baseline_us / pto_us`, steady-state median microseconds
- **Correctness gate**: element-wise comparison against the reference output, `maxdiff < 0.02`, plus functional validation
- **Environment**: Ascend 910C, CANN >= 9.1; machine and date recorded per component

A component-level number measures the kernel in isolation; the end-to-end gain depends on the kernel's share of a step and on integration overhead. The end-to-end protocol is in `docs/measurement.md`.
