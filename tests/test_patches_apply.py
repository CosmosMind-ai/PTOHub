# Copyright 2026 CosmosMind
# SPDX-License-Identifier: Apache-2.0
"""Every standalone component patch must git-apply --check on the pinned base tree.

Run with the base trees prepared, e.g.:
    pytest tests/test_patches_apply.py --base-tree /path/to/base
or  PTOHUB_BASE=/path/to/base pytest tests/test_patches_apply.py
Skips when the base trees are not provisioned.
"""
import os
import subprocess

import pytest

from pto_hub.registry import scan


@pytest.mark.parametrize("comp", scan(), ids=lambda c: c.name)
def test_standalone_patch_applies(comp, base_dir):
    if comp.mount_class != "standalone":
        pytest.skip("on_stack component")
    if not base_dir or not os.path.isdir(os.path.join(base_dir, comp.repo)):
        pytest.skip("base tree not provisioned (pass --base-tree or set PTOHUB_BASE)")
    r = subprocess.run(["git", "apply", "--check", comp.patch],
                       cwd=os.path.join(base_dir, comp.repo),
                       capture_output=True, text=True)
    assert r.returncode == 0, f"{comp.name}: {r.stderr[:300]}"
