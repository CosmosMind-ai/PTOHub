#!/usr/bin/env bash
# Copyright 2026 CosmosMind
# SPDX-License-Identifier: Apache-2.0
# Full verification: fresh pinned base trees, reference stack applies,
# every standalone component applies solo.
# Usage: tools/verify_all.sh [--workdir DIR]
set -euo pipefail

WORK=""
while [ $# -gt 0 ]; do
  case "$1" in
    --workdir) WORK="$2"; shift 2;;
    --workdir=*) WORK="${1#*=}"; shift;;
    *) [ -z "$WORK" ] && WORK="$1"; shift;;
  esac
done
WORK="${WORK:-/tmp/ptohub_verify_full}"
HUB="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH="$HUB"

echo "== bootstrap base trees =="
python3 -m pto_hub.cli bootstrap --workdir "$WORK"

echo "== reference stack applies =="
python3 -m pto_hub.cli stack --workdir "$WORK" --dry-run

echo "== standalone components =="
python3 -m pto_hub.cli verify --workdir "$WORK"

echo "ALL CHECKS PASSED"
