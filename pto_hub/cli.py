# Copyright 2026 CosmosMind
# SPDX-License-Identifier: Apache-2.0
"""pto-hub CLI: list / install / stack / bootstrap / verify."""
import argparse
import os
import sys

from .installer import ensure_base_tree, install, install_stack
from .registry import pins, scan, scan_kernels

HERE = os.path.dirname(os.path.abspath(__file__))
HUB = os.path.dirname(HERE)
STACK_DIR = os.path.join(HUB, "stacks", "reference-128k")


def main():
    ap = argparse.ArgumentParser("pto-hub", description="PTO Component Hub CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_ls = sub.add_parser("list", help="list components")
    p_ls.add_argument("--subsys", help="filter by subsystem / layer")
    p_ls.add_argument("--stack", action="store_true", help="reference stack members only")
    p_ls.add_argument("--kernels", action="store_true", help="list PTO kernel components")
    p_ls.add_argument("--min-speedup", type=float, default=0.0)

    p_in = sub.add_parser("install", help="mount components onto the pinned base trees")
    p_in.add_argument("components", nargs="+", help="component names")
    p_in.add_argument("--workdir", required=True, help="dir containing vllm/ and vllm-ascend/ trees")
    p_in.add_argument("--dry-run", action="store_true", help="preflight only, no mutation")

    p_st = sub.add_parser("stack", help="apply the reference-128k stack")
    p_st.add_argument("--workdir", required=True)
    p_st.add_argument("--dry-run", action="store_true")

    p_bs = sub.add_parser("bootstrap", help="prepare the pinned base trees")
    p_bs.add_argument("--workdir", required=True)
    p_bs.add_argument("--vllm-repo", default="https://github.com/vllm-project/vllm.git")
    p_bs.add_argument("--ascend-repo", default="https://github.com/vllm-project/vllm-ascend.git")

    p_vf = sub.add_parser("verify", help="preflight every standalone component (CI)")
    p_vf.add_argument("--workdir", required=True)

    args = ap.parse_args()
    if args.cmd == "list":
        if args.kernels:
            for k in scan_kernels(args.subsys):
                if args.min_speedup and (k.speedup or 0) < args.min_speedup:
                    continue
                sp = f" x{k.speedup}" if k.speedup else ""
                print(f"{k.subsystem:12s} {k.name:52s} kernel{sp}")
            return
        comps = scan(args.subsys, args.stack)
        for c in comps:
            if args.min_speedup and (c.speedup or 0) < args.min_speedup:
                continue
            sp = f" x{c.speedup}" if c.speedup else ""
            tag = " [stack]" if c.stack_member else ""
            print(f"{c.subsystem:12s} {c.name:48s} {c.repo:12s} {c.mount_class:10s}{sp}{tag}")
        return
    if args.cmd == "bootstrap":
        p = pins()
        vt, at = ensure_base_tree(args.workdir, p["vllm"], p["vllm-ascend"],
                                  args.vllm_repo, args.ascend_repo)
        print(f"base trees ready: {vt} @ {p['vllm'][:8]}, {at} @ {p['vllm-ascend'][:8]}")
        return
    if args.cmd == "install":
        names = set(args.components)
        comps = [c for c in scan() if c.name in names]
        missing = names - {c.name for c in comps}
        if missing:
            sys.exit(f"unknown components: {sorted(missing)}")
        ok, failed = install(comps, args.workdir, args.dry_run)
        for n, st in ok:
            print(f"OK   {n} ({st})")
        for n, err in failed:
            print(f"FAIL {n}: {err}")
        sys.exit(1 if failed else 0)
    if args.cmd == "stack":
        for name, res in install_stack(STACK_DIR, args.workdir, args.dry_run):
            print(f"{name}: {res}")
        return
    if args.cmd == "verify":
        comps = [c for c in scan() if c.mount_class == "standalone"]
        ok, failed = install(comps, args.workdir, dry_run=True)
        print(f"standalone components: {len(ok)} ok, {len(failed)} failed")
        for n, err in failed:
            print(f"FAIL {n}: {err}")
        sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
