# Measurement Protocol

How every number in this library was measured: environment, method, and acceptance criteria.

## Environment

- Hardware: Ascend 910C (8-card TP8/EP8), aarch64 host
- Software: CANN >= 9.1, torch 2.10.0, torch-npu 2.10.0.post4, triton-ascend 3.2.2
- Model: DeepSeek V4.1-Flash W4A8 (mtpq draft + engram int8)
- Base trees: the two pins in `BASELINE.md`

## Component level (kernel bench)

- Method: the PTO kernel and the corresponding CANN eager implementation run at identical input shapes for repeated rounds; the steady-state median latency is recorded
- Recorded fields (`BENCH.json`): `pto_us`, `cann_baseline_us`, `speedup_vs_cann`, `maxdiff`, machine and date
- Correctness gate: element-wise comparison against the reference output, `maxdiff < 0.02`, plus functional validation; a component is counted only if it passes. The shipped number is the recorded maxdiff; every component in this library measures below 0.02. Per-component harnesses may apply a stricter tolerance while tuning (for example 0.008); the recorded value is what counts
- Baseline rule: the reference arm must be the production CANN operator sequence for that stage (real `torch` / `torch_npu` device operators). Simulated or proxy baselines (for example Python loops standing in for host-side logic) are not accepted, and eager-floor timings are not accepted for components whose production path runs under graph capture
- Note: a component-level speedup measures the kernel in isolation; the end-to-end gain depends on the kernel's share of a step and on integration overhead

## End to end (serving)

- 2048 workload: 2048-token prompt / 256-token output per request, calibrated corpus, ignore_eos, temperature=0; c1 single-stream tok/s plus c8/c16 aggregate throughput over the steady-state decode window, median of 3 rounds per arm (cN = N concurrent requests)
- 128K workload: 128K-context concurrent burst, steady-state decode window, median ms/step plus aggregate tok/s
- Baseline discipline: the reference arm is always measured in the same session on the same machine, never from historical numbers; noise band +/-0.3%, a win requires more than +0.3% (the 128K line resolves down to +/-0.6%)
- Identity gate: 8 fixed prompts decoded greedily, outputs compared between arms against the machine's noise floor

## Reproducibility

- Every measured component ships a `BENCH.json`; kernel components additionally ship the raw harness output as `EVIDENCE.json`
- Every patch's applicability and the reference stack's byte-exact reproduction of the measured tree are re-runnable via `tools/verify_all.sh`
