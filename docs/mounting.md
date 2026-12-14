# Mounting Guide

## Mount classes

| Class | Meaning | Prerequisite |
|---|---|---|
| `standalone` | applies on its own to the pinned base (`git apply --check` verified) | a clean pinned tree |
| `on_stack` | touches code introduced by the reference stack (for example, a refinement of a stack member) | apply `stacks/reference-128k` first |

Each component's class is recorded in its README and in `components/INDEX.json`. The CLI enforces the ordering: `pto-hub stack` first, `pto-hub install` afterwards.

## Applying a component

```bash
cd vllm-ascend   # or vllm, depending on the component's target tree
git apply <hub>/components/<subsys>/<name>/<name>.patch
```

Idempotence: re-applying is rejected by git; the CLI detects already-applied components via `git apply --reverse --check` and skips them.

## Mutual exclusion

Two components editing the same region of the same file can contend for context (git reports "patch does not apply"). Treat them as alternative variants and pick one; the reference stack records the combination that was measured.

## Kernel components (kernels/)

Components under `kernels/` are PTO kernel source modules, not patches. To integrate:

1. Copy the kernel file into an importable location in the tree (for example `vllm_ascend/models/deepseek_v41/`).
2. Import it at the call site and route the target operator to it. A kernel aligned to a capture tier is compiled into the graph at capture time and replays with zero host-side cost.
3. The correctness gate and measurement protocol are in `docs/measurement.md`; the raw harness output per component is in its `EVIDENCE.json`.

Kernel files depend on `pypto` (shipped with CANN >= 9.1) and `torch-npu`. The bench harness they import is included at `benchmarks/cap_bench_lib.py`; copy it next to a kernel script (or add that directory to `PYTHONPATH`) to reproduce the measurement on a 910C machine.

## Verification

```bash
# full check: every standalone component git-apply --check on the pinned base
bash tools/verify_all.sh --workdir /path/to/base

# or via the CLI (after bootstrap)
pto-hub verify --workdir /path/to/base
```
