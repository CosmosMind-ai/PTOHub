# Copyright 2026 CosmosMind
# SPDX-License-Identifier: Apache-2.0
"""Hardware-gated numeric re-verification of kernel components.

Runs only on a 910C machine with torch_npu + pypto + CANN available. Each
selected kernel component's own script is executed; its freshly measured
maxdiff must pass the correctness gate and its speedup must land within 20%
of the recorded BENCH.json value.

    pytest tests/test_kernel_bench.py                # probe a small sample
    pytest tests/test_kernel_bench.py --kernel NAME  # one component
"""
import json
import os
import subprocess
import sys

import pytest

from pto_hub.registry import scan_kernels

BENCH_LIB = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                         "benchmarks")


def _has_npu():
    try:
        import pypto  # noqa: F401
        import torch_npu  # noqa: F401
        return True
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _has_npu(), reason="requires 910C NPU + CANN pypto")


def _run_component(k):
    d = k.path
    scripts = [f for f in os.listdir(d) if f.endswith(".py")]
    if not scripts:
        return None, "no script"
    env = dict(os.environ)
    env["PYTHONPATH"] = BENCH_LIB + os.pathsep + d + os.pathsep + env.get("PYTHONPATH", "")
    r = subprocess.run([sys.executable, scripts[0]], cwd=d, env=env,
                       capture_output=True, text=True, timeout=1800)
    line = next((ln for ln in r.stdout.splitlines() if ln.startswith("CAP_BENCH ")), None)
    if line is None:
        return None, f"no CAP_BENCH line: {r.stderr[-200:]}"
    out = dict(kv.split("=") for kv in line[len("CAP_BENCH "):].split())
    return out, None


_ALL = scan_kernels()
_SAMPLE = set(k.name for k in _ALL[:20])  # deterministic probe subset


@pytest.fixture(scope="session")
def kernel_filter(request):
    return request.config.getoption("--kernel")


@pytest.mark.parametrize("kern", _ALL, ids=lambda k: k.name)
def test_kernel_bench_reproduces(kern, kernel_filter):
    if kernel_filter:
        if kern.name != kernel_filter:
            pytest.skip("not selected by --kernel")
    elif kern.name not in _SAMPLE:
        pytest.skip("probe subset (use --kernel NAME to run a specific component)")
    out, err = _run_component(kern)
    assert err is None, f"{kern.name}: {err}"
    assert out["ok"] == "1", f"{kern.name}: correctness gate failed (maxdiff={out.get('maxdiff')})"
    bench = json.load(open(os.path.join(kern.path, "BENCH.json")))
    fresh = float(out["cann_us"]) / float(out["pto_us"])
    want = bench["speedup_vs_cann"]
    assert abs(fresh - want) / want <= 0.20, f"{kern.name}: fresh x{fresh:.2f} vs recorded x{want:.2f}"
