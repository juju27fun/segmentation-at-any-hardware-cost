#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
WORKSPACE_DIR="$(cd "${PROJECT_DIR}/.." && pwd)"
cd "${WORKSPACE_DIR}"

PYTHON_BIN="${PYTHON_BIN:-.venv/bin/python}"
FROZEN_DIR="${FROZEN_DIR:-artifacts/segmentation-at-any-hardware-cost/p2_final_objective_factorial_e10}"
OUTPUT_DIR="${OUTPUT_DIR:-artifacts/segmentation-at-any-hardware-cost/p2_gate_a_corrected_external_background_20260712}"
CACHE_ROOT="${CACHE_ROOT:-datasets/interim/segmentation-at-any-hardware-cost/p2_c1_multimodal_dual_clean_jupyter_gain_composition_strong_v1}"
SOURCE_ROOT="${SOURCE_ROOT:-datasets/processed/particles2snr-f-dual-clean-c1-yolo-4class/v1}"
BACKGROUND_MANIFEST="${BACKGROUND_MANIFEST:-artifacts/cross-project/reports/background_stress_pool_audit_20260709/background_stress_candidates.csv}"
THRESHOLDS="${THRESHOLDS:-0.01,0.02,0.03,0.04,0.05,0.06,0.08,0.1,0.15,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9}"
BATCH_SIZE="${BATCH_SIZE:-32}"
RUN_REGEX="${RUN_REGEX:-(final_obj_(plain|scale_only|event_only)_s[0-9]+|abl_c1_raw_s[0-9]+)$}"

mkdir -p "${OUTPUT_DIR}/cache_audit" "${OUTPUT_DIR}/gate_a_audit"

before="$(sha256sum "${FROZEN_DIR}/artifact_inventory.sha256" | cut -d' ' -f1)"

"${PYTHON_BIN}" segmentation-at-any-hardware-cost/scripts/data/verify_feature_cache.py \
  --root "${CACHE_ROOT}" \
  --expected-source "${SOURCE_ROOT}" \
  --allow-source-relocation
cp "${CACHE_ROOT}/feature_cache_audit.json" "${OUTPUT_DIR}/cache_audit/feature_cache_audit.json"

"${PYTHON_BIN}" segmentation-at-any-hardware-cost/scripts/calibration/calibrate_p2_thresholds.py \
  --output-dir "${OUTPUT_DIR}" \
  --runs-dir "${FROZEN_DIR}/runs" \
  --checkpoint-dir "${FROZEN_DIR}" \
  --run-tag-regex "${RUN_REGEX}" \
  --background-manifest "${BACKGROUND_MANIFEST}" \
  --thresholds "${THRESHOLDS}" \
  --max-background-fpr 0.01,0.05,0.10 \
  --batch-size "${BATCH_SIZE}" \
  --topk-per-level 200 \
  --output-suffix _gate_a_corrected_stress

set +e
"${PYTHON_BIN}" segmentation-at-any-hardware-cost/scripts/summarization/summarize_p2_finalization.py \
  --runs-dir "${FROZEN_DIR}/runs" \
  --expected-seeds "7 42 123" \
  --standard-calibration "${FROZEN_DIR}/calibrated_thresholds_final_standard.json" \
  --stress-calibration "${OUTPUT_DIR}/calibrated_thresholds_gate_a_corrected_stress.json" \
  --diagnostics-dir "${FROZEN_DIR}/diagnostics" \
  --target-fpr 0.10 \
  --output-dir "${OUTPUT_DIR}/corrected_selection"
selection_status=$?
set -e
if [[ "${selection_status}" -ne 0 && "${selection_status}" -ne 2 ]]; then
  exit "${selection_status}"
fi
test -f "${OUTPUT_DIR}/corrected_selection/final_objective_selection.json"

"${PYTHON_BIN}" segmentation-at-any-hardware-cost/scripts/audit/audit_p2_class_identity.py \
  --source-root "${SOURCE_ROOT}" \
  --cache-root "${CACHE_ROOT}" \
  --factorial-root "${FROZEN_DIR}" \
  --external-background-manifest "${BACKGROUND_MANIFEST}" \
  --stress-calibration "${OUTPUT_DIR}/calibrated_thresholds_gate_a_corrected_stress.json" \
  --output-dir "${OUTPUT_DIR}/gate_a_audit"

after="$(sha256sum "${FROZEN_DIR}/artifact_inventory.sha256" | cut -d' ' -f1)"
test "${before}" = "${after}"

"${PYTHON_BIN}" - "${OUTPUT_DIR}" "${FROZEN_DIR}" "${before}" <<'PY'
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

output, frozen, inventory_hash = map(Path, sys.argv[1:])
audit = json.loads((output / "gate_a_audit/class_identity_audit.json").read_text())
selection = json.loads((output / "corrected_selection/final_objective_selection.json").read_text())
selection_run = json.loads((output / "corrected_selection/run.json").read_text())
run = {
    "schema_version": 1,
    "project": "segmentation-at-any-hardware-cost",
    "run_id": output.name,
    "kind": "p2_gate_a_corrected_external_background_evaluation",
    "status": "complete" if audit["status"] == "pass" else "failed",
    "created_at": datetime.now(timezone.utc).isoformat(),
    "command": "segmentation-at-any-hardware-cost/scripts/experiments/run_p2_gate_a_correction.sh",
    "dataset": "particles2snr-f-dual-clean-c1-yolo-4class@v1",
    "repositories": selection_run["repositories"],
    "frozen_factorial_bundle": str(frozen),
    "frozen_inventory_sha256": str(inventory_hash),
    "correction": "fail-closed external background path resolution and corrected stress-only re-evaluation",
    "training_performed": False,
    "gate_a_status": audit["status"],
    "corrected_selection_status": selection["status"],
    "corrected_selection_reason": selection["selection_reason"],
}
(output / "run.json").write_text(json.dumps(run, indent=2) + "\n")
PY

find "${OUTPUT_DIR}" -type f ! -name artifact_inventory.sha256 -print0 \
  | sort -z | xargs -0 sha256sum > "${OUTPUT_DIR}/artifact_inventory.sha256"

echo "[p2-gate-a] complete: ${OUTPUT_DIR}"
