# Contributing

Contributions welcome. The delivery unit and its gate depend on the component form:

## PTO kernel components (`kernels/`)

1. The kernel source module, importable and runnable on a 910C machine with CANN >= 9.1
2. `BENCH.json`: the measurement summary (`pto_us` / `cann_baseline_us` / `speedup_vs_cann` / `maxdiff` / machine / date)
3. `EVIDENCE.json`: the raw harness output of the measured run
4. `README.md`: mechanism, integration path, and the measured result

The baseline rule applies: the reference arm must be the production CANN operator sequence at identical shapes (see `docs/measurement.md`).

## Serving patch components (`components/`)

1. A git patch that applies cleanly to its pinned target tree (`git apply --check` passes; `bash tools/verify_all.sh --workdir <dir>` covers every standalone component)
2. `README.md`: attach point, form, semantics, mount class
3. Evidence of effect: a `BENCH.json` with a real component-level measurement, or a recorded end-to-end result (the reference-stack membership in `stacks/reference-128k/MANIFEST.json` counts as the latter)

Components evolve continuously from an autonomous RSI pipeline; manual additions go through the same gates.

## Toolchain

`ruff check pto_hub tests benchmarks tools` and `pre-commit` (`.pre-commit-config.yaml`) cover the repo's own tooling. `components/` and `kernels/` are measured artifacts of record: they ship exactly as measured and stay out of style enforcement.

Tests: `pytest tests/` runs the structural gates anywhere (index/evidence consistency). Patch application needs the base trees (`--base-tree`), and `tests/test_kernel_bench.py` reruns the numeric benches on a 910C machine (`--kernel NAME` for a single component).
