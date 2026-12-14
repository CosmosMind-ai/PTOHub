#!/usr/bin/env bash
# Copyright 2026 CosmosMind
# SPDX-License-Identifier: Apache-2.0
# End-to-end launch example: prepare the pinned base trees, mount components, serve.
set -euo pipefail

WORKDIR=${1:-/tmp/pto_hub_demo}
shift 2>/dev/null || true
COMPONENTS=("$@")   # e.g.: ./serve_demo.sh /tmp/demo pto_prefill_gap_ticket hbg_step_field_materialize

echo "== 1. Prepare the pinned base trees =="
pto-hub bootstrap --workdir "$WORKDIR"

echo "== 2. (Optional) Apply the reference stack =="
echo "   pto-hub stack --workdir $WORKDIR"

echo "== 3. Mount the selected components =="
if ((${#COMPONENTS[@]})); then
  pto-hub install "${COMPONENTS[@]}" --workdir "$WORKDIR"
fi

echo "== 4. Serve (your environment's usual launch) =="
echo "e.g.: cd $WORKDIR/vllm-ascend && python -m vllm.entrypoints.openai.api_server --model <model path> ..."
echo "Done. Components are mounted on the base trees and take effect at serve time."
