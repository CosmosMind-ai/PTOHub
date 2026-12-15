# Copyright 2026 CosmosMind
# SPDX-License-Identifier: Apache-2.0
"""Index and evidence consistency: every shipped component carries the data
its form requires, and the index agrees with the filesystem. Runs anywhere."""
import json
import os

from pto_hub.registry import HUB, INDEX, scan, scan_kernels

REQUIRED_BENCH_FIELDS = {"pto_us", "cann_baseline_us", "speedup_vs_cann", "maxdiff"}


def test_index_paths_exist():
    missing = []
    for c in scan():
        if not os.path.isfile(c.patch):
            missing.append(c.name)
    for k in scan_kernels():
        if not os.path.isdir(k.path):
            missing.append(k.name)
    assert not missing, f"index entries with missing paths: {missing[:5]}"


def test_kernel_components_carry_bench_and_evidence():
    bad = []
    for k in scan_kernels():
        bench = os.path.join(k.path, "BENCH.json")
        evid = os.path.join(k.path, "EVIDENCE.json")
        if not os.path.isfile(bench):
            bad.append((k.name, "no BENCH.json"))
            continue
        data = json.load(open(bench))
        miss = REQUIRED_BENCH_FIELDS - set(data)
        if miss:
            bad.append((k.name, f"BENCH.json missing {sorted(miss)}"))
            continue
        ref = data["cann_baseline_us"] / data["pto_us"]
        if abs(ref - data["speedup_vs_cann"]) / max(data["speedup_vs_cann"], 1e-9) > 0.01:
            bad.append((k.name, "speedup does not match latencies"))
        if not os.path.isfile(evid):
            bad.append((k.name, "no EVIDENCE.json"))
    assert not bad, f"kernel components failing evidence rules: {bad[:5]}"


def test_patch_components_carry_evidence():
    idx = json.load(open(INDEX))
    bad = []
    for c in idx["components"]:
        d = os.path.dirname(os.path.join(HUB, c["patch"]))
        has_bench = os.path.isfile(os.path.join(d, "BENCH.json"))
        has_e2e = bool(c.get("e2e_evidence")) or c.get("stack_member")
        if not (has_bench or has_e2e):
            bad.append(c["name"])
    assert not bad, f"patch components without any evidence: {bad[:5]}"


def test_recorded_maxdiff_within_gate():
    bad = []
    for k in scan_kernels():
        data = json.load(open(os.path.join(k.path, "BENCH.json")))
        if data.get("maxdiff") is not None and not data["maxdiff"] < 0.02:
            bad.append((k.name, data["maxdiff"]))
    assert not bad, f"recorded maxdiff at or above the 0.02 gate: {bad[:5]}"


def test_stack_manifest_members_resolve():
    man = json.load(open(os.path.join(HUB, "stacks", "reference-128k", "MANIFEST.json")))
    by_name = {c.name: c for c in scan()}
    missing = [m["name"] for m in man["members"] if m["name"] not in by_name]
    assert not missing, f"stack members missing from library: {missing}"


def test_readme_numbers_match_index():
    """README/stack/CHANGELOG headline numbers must equal INDEX.json (single source of truth)."""
    idx = json.load(open(INDEX))
    n_k = len(idx["kernels"])
    n_c = len(idx["components"])
    n_e2e = sum(1 for c in idx["components"] if c.get("e2e_evidence"))
    cn = open(os.path.join(HUB, "README.md")).read()
    en = open(os.path.join(HUB, "README_EN.md")).read()
    assert f"Components-{n_k + n_c}-" in cn, "badge count mismatch (README.md)"
    assert f"Components-{n_k + n_c}-" in en, "badge count mismatch (README_EN.md)"
    assert f"{n_k} 件 PTO 内核组件" in cn or f"**{n_k}" in cn
    assert f"{n_k} PTO kernel components" in en
    assert f"{n_c} 件" in cn and f"{n_c})" in en
    assert f"{n_e2e} 件" in cn and f"{n_e2e} with measured" in en
    man = json.load(open(os.path.join(HUB, "stacks", "reference-128k", "MANIFEST.json")))
    stack_readme = open(os.path.join(HUB, "stacks", "reference-128k", "README.md")).read()
    assert f"{len(man['members'])}-component" in stack_readme, "stack member count drift"
