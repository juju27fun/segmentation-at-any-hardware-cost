#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
WORKSPACE_DIR="$(cd "${PROJECT_DIR}/.." && pwd)"
cd "${WORKSPACE_DIR}"

PYTHON_BIN="${PYTHON_BIN:-.venv/bin/python}"
OUTPUT_DIR="${OUTPUT_DIR:-artifacts/segmentation-at-any-hardware-cost/p2_final_confirmation_e10}"
BATCH_SIZE="${BATCH_SIZE:-32}"
ALL_SEEDS="${ALL_SEEDS:-7 11 42 99 123}"
CALIBRATION="${CALIBRATION:-${OUTPUT_DIR}/calibrated_thresholds_final_standard.json}"
SELECTION="${SELECTION:-${OUTPUT_DIR}/final_objective_selection.json}"

test -f "${CALIBRATION}"
test -f "${SELECTION}"

selected="$(${PYTHON_BIN} -c 'import json,sys; print(json.load(open(sys.argv[1], encoding="utf-8"))["selected_variant"])' "${SELECTION}")"
comparator="$(${PYTHON_BIN} -c 'import json,sys; print(json.load(open(sys.argv[1], encoding="utf-8"))["comparator_variant"])' "${SELECTION}")"
variants="${selected},${comparator}"

echo "[p2-final-diagnostics] selected=${selected} comparator=${comparator}"
"${PYTHON_BIN}" segmentation-at-any-hardware-cost/scripts/audit/check_gpu_access.py --require-cuda
"${PYTHON_BIN}" -m pytest -q \
  segmentation-at-any-hardware-cost/tests/test_p2_diagnostics.py \
  segmentation-at-any-hardware-cost/tests/test_p2_finalization.py

for run_json in "${OUTPUT_DIR}"/runs/*.json; do
  "${PYTHON_BIN}" segmentation-at-any-hardware-cost/scripts/audit/diagnose_p2_run.py \
    --output-dir "${OUTPUT_DIR}" \
    --checkpoint-dir "${OUTPUT_DIR}" \
    --run-json "${run_json}" \
    --split test \
    --threshold-source calibrated \
    --calibrated-thresholds "${CALIBRATION}" \
    --calibrated-target-fpr 0.10 \
    --artifact-suffix _final_fpr010 \
    --batch-size "${BATCH_SIZE}"
done

"${PYTHON_BIN}" segmentation-at-any-hardware-cost/scripts/summarization/summarize_p2_finalization.py \
  --runs-dir "${OUTPUT_DIR}/runs" \
  --expected-seeds "${ALL_SEEDS}" \
  --expected-variants "${variants}" \
  --diagnostics-dir "${OUTPUT_DIR}/diagnostics" \
  --output-dir "${OUTPUT_DIR}/final_analysis"

echo "[p2-final-diagnostics] complete: ${OUTPUT_DIR}/final_analysis"
