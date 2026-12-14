# Copyright 2026 CosmosMind
# SPDX-License-Identifier: Apache-2.0
"""Installer: prepares the pinned base trees and applies component patches.

Reproducibility notes:
  - vllm: the pin is tag v0.27.1 exactly, so a shallow tag clone suffices.
  - vllm-ascend: the pin is an object in the public repo network; a full
    (or --filter=blob:none) clone contains it, then checkout the pin.
"""
import os
import subprocess

VLLM_TAG = "v0.27.1"


def _git(tree, *args):
    return subprocess.run(["git", *args], cwd=tree, capture_output=True, text=True)


def _prep(path, repo, pin, shallow_tag=None):
    if not os.path.isdir(os.path.join(path, ".git")):
        cmd = ["git", "clone", "-q"]
        if shallow_tag:
            cmd += ["--depth", "1", "--branch", shallow_tag]
        else:
            cmd += ["--filter=blob:none"]
        cmd += [repo, path]
        subprocess.run(cmd, check=True)
    r = _git(path, "rev-parse", "HEAD")
    if r.stdout.strip() != pin:
        c = _git(path, "checkout", "-q", pin)
        if c.returncode != 0:
            _git(path, "fetch", "-q", "--unfilter", "origin")
            c = _git(path, "checkout", "-q", pin)
            if c.returncode != 0:
                raise RuntimeError(f"cannot checkout pin {pin} in {path}: {c.stderr}")
    _git(path, "reset", "--hard", "-q")
    _git(path, "clean", "-fdq")


def ensure_base_tree(workdir, vllm_pin, ascend_pin, vllm_repo, ascend_repo):
    """Prepare the pinned base trees: vllm + vllm-ascend at their pins."""
    vt = os.path.join(workdir, "vllm")
    at = os.path.join(workdir, "vllm-ascend")
    _prep(vt, vllm_repo, vllm_pin, shallow_tag=VLLM_TAG)
    _prep(at, ascend_repo, ascend_pin)
    return vt, at


def _apply_one(tree, patch, dry_run):
    r = _git(tree, "apply", "--check", patch)
    if r.returncode == 0:
        if not dry_run:
            _git(tree, "apply", patch)
        return "applied"
    r2 = _git(tree, "apply", "--reverse", "--check", patch)
    if r2.returncode == 0:
        return "already"  # idempotent
    return (r.stderr or "").strip()[:300]


def install(comps, workdir, dry_run=False):
    """Apply components onto their target base trees under `workdir`.

    Each component declares its target repo; patches route accordingly.
    mount_class=on_stack components require the reference stack applied first.
    Returns (ok, failed) where failed carries reasons.
    """
    vt = os.path.join(workdir, "vllm")
    at = os.path.join(workdir, "vllm-ascend")
    trees = {"vllm": vt, "vllm-ascend": at}
    ok, failed = [], []
    for c in comps:
        tree = trees[c.repo]
        res = _apply_one(tree, c.patch, dry_run)
        if res in ("applied", "already"):
            ok.append((c.name, res))
        else:
            failed.append((c.name, res))
    return ok, failed


def install_stack(stack_dir, workdir, dry_run=False):
    """Apply the reference stack patches (vllm + vllm-ascend)."""
    vt = os.path.join(workdir, "vllm")
    at = os.path.join(workdir, "vllm-ascend")
    out = []
    for tree, name in ((vt, "vllm.patch"), (at, "vllm-ascend.patch")):
        p = os.path.join(stack_dir, name)
        res = _apply_one(tree, p, dry_run)
        out.append((name, res))
    return out
