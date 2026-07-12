#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
WORKSPACE_DIR="$(cd "${PROJECT_DIR}/.." && pwd)"
cd "${WORKSPACE_DIR}"

PYTHON_BIN="${PYTHON_BIN:-.venv/bin/python}"
FROZEN_DIR="${FROZEN_DIR:-artifacts/segmentation-at-any-hardware-cost/p2_final_objective_factorial_e10}"
GATE_A_DIR="${GATE_A_DIR:-artifacts/segmentation-at-any-hardware-cost/p2_gate_a_corrected_external_background_20260712}"
OUTPUT_DIR="${OUTPUT_DIR:-artifacts/segmentation-at-any-hardware-cost/p2_final_class_collapse_audit_20260712}"
BACKGROUND_MANIFEST="${BACKGROUND_MANIFEST:-artifacts/cross-project/reports/background_stress_pool_audit_20260709/background_stress_candidates.csv}"
BATCH_SIZE="${BATCH_SIZE:-32}"

mkdir -p "${OUTPUT_DIR}/class_collapse"

"${PYTHON_BIN}" -m pytest -q \
  segmentation-at-any-hardware-cost/tests/test_p2_class_collapse_audit.py \
  segmentation-at-any-hardware-cost/tests/test_p2_post_decode_audit.py

args=()
if [[ -n "${RUN_TAG:-}" ]]; then
  args+=(--run-tag "${RUN_TAG}")
fi

"${PYTHON_BIN}" segmentation-at-any-hardware-cost/scripts/audit/audit_p2_class_collapse.py \
  --factorial-root "${FROZEN_DIR}" \
  --corrected-stress-calibration "${GATE_A_DIR}/calibrated_thresholds_gate_a_corrected_stress.json" \
  --external-background-manifest "${BACKGROUND_MANIFEST}" \
  --output-dir "${OUTPUT_DIR}/class_collapse" \
  --repo-root "${WORKSPACE_DIR}" \
  --batch-size "${BATCH_SIZE}" \
  "${args[@]}"

echo "[p2-class-collapse] complete: ${OUTPUT_DIR}/class_collapse"
