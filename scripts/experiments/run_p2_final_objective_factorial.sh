#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
WORKSPACE_DIR="$(cd "${PROJECT_DIR}/.." && pwd)"
cd "${WORKSPACE_DIR}"

PYTHON_BIN="${PYTHON_BIN:-.venv/bin/python}"
HARD_CACHE="${HARD_CACHE:-datasets/interim/segmentation-at-any-hardware-cost/p2_c1_multimodal_dual_clean_jupyter_gain_composition_strong_v1}"
SOURCE_COMBINED_DIR="${SOURCE_COMBINED_DIR:-artifacts/segmentation-at-any-hardware-cost/p2_dual_clean_channel_confirm_range_m32_48_e10_20260710}"
OUTPUT_DIR="${OUTPUT_DIR:-artifacts/segmentation-at-any-hardware-cost/p2_final_objective_factorial_e10}"
BACKGROUND_MANIFEST="${BACKGROUND_MANIFEST:-artifacts/cross-project/reports/background_stress_pool_audit_20260709/background_stress_candidates.csv}"
EPOCHS="${EPOCHS:-10}"
BATCH_SIZE="${BATCH_SIZE:-16}"
NUM_WORKERS="${NUM_WORKERS:-2}"
PARAM_BUDGET="${PARAM_BUDGET:-500000}"
SEEDS="${SEEDS:-7 42 123}"
THRESHOLDS="${THRESHOLDS:-0.01,0.02,0.03,0.04,0.05,0.06,0.08,0.1,0.15,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9}"
TARGET_FPRS="${TARGET_FPRS:-0.01,0.05,0.10}"
RUN_REGEX="${RUN_REGEX:-(final_obj_(plain|scale_only|event_only)_s[0-9]+|abl_c1_raw_s[0-9]+)$}"
MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-p2-final-objective-${SLURM_JOB_ID:-manual}}"
export MPLCONFIGDIR

mkdir -p "${OUTPUT_DIR}/runs" "${OUTPUT_DIR}/preflight" "${OUTPUT_DIR}/selection" "${MPLCONFIGDIR}"

echo "[p2-final-objective] GPU preflight"
"${PYTHON_BIN}" segmentation-at-any-hardware-cost/scripts/audit/check_gpu_access.py \
  --require-cuda \
  --json-out "${OUTPUT_DIR}/preflight/gpu.json"

echo "[p2-final-objective] cache verification"
"${PYTHON_BIN}" segmentation-at-any-hardware-cost/scripts/data/verify_feature_cache.py --root "${HARD_CACHE}"

echo "[p2-final-objective] focused tests"
"${PYTHON_BIN}" -m pytest -q segmentation-at-any-hardware-cost/tests

for seed in ${SEEDS}; do
  tag="tcn1d-fcos-p2-seed${seed}-abl_c1_raw_s${seed}"
  test -f "${SOURCE_COMBINED_DIR}/runs/${tag}.json"
  test -f "${SOURCE_COMBINED_DIR}/${tag}_best.pth"
  if [[ ! -f "${OUTPUT_DIR}/runs/${tag}.json" ]]; then
    cp "${SOURCE_COMBINED_DIR}/runs/${tag}.json" "${OUTPUT_DIR}/runs/${tag}.json"
  fi
  "${PYTHON_BIN}" segmentation-at-any-hardware-cost/scripts/data/normalize_p2_run_dataset.py \
    --run-json "${OUTPUT_DIR}/runs/${tag}.json" \
    --dataset "${HARD_CACHE}"
  if [[ ! -f "${OUTPUT_DIR}/${tag}_best.pth" ]]; then
    cp "${SOURCE_COMBINED_DIR}/${tag}_best.pth" "${OUTPUT_DIR}/${tag}_best.pth"
  fi
done

echo "[p2-final-objective] audit normalized retained corrected scale+event runs"
"${PYTHON_BIN}" segmentation-at-any-hardware-cost/scripts/summarization/summarize_p2_finalization.py \
  --runs-dir "${OUTPUT_DIR}/runs" \
  --expected-seeds "${SEEDS}" \
  --expected-variants scale_event \
  --output-dir "${OUTPUT_DIR}/preflight/reuse_audit"

train_variant() {
  local variant="$1"
  local seed="$2"
  shift 2
  local run_id="final_obj_${variant}_s${seed}"
  local tag="tcn1d-fcos-p2-seed${seed}-${run_id}"
  if [[ -f "${OUTPUT_DIR}/runs/${tag}.json" && -f "${OUTPUT_DIR}/${tag}_best.pth" ]]; then
    echo "[p2-final-objective] reuse complete ${variant} seed ${seed}"
    return
  fi
  echo "[p2-final-objective] train ${variant} seed ${seed}"
  "${PYTHON_BIN}" segmentation-at-any-hardware-cost/scripts/training/train_p2_detection.py \
    --data-dir "${HARD_CACHE}" \
    --output-dir "${OUTPUT_DIR}" \
    --channels signal \
    --epochs "${EPOCHS}" \
    --batch-size "${BATCH_SIZE}" \
    --num-workers "${NUM_WORKERS}" \
    --param-budget "${PARAM_BUDGET}" \
    --background-sample-weight 2 \
    --fcos-range-multipliers 32,48 \
    --seed "${seed}" \
    --run-id "${run_id}" \
    "$@"
}

for seed in ${SEEDS}; do
  train_variant plain "${seed}"
  train_variant scale_only "${seed}" \
    --lambda-scale-ord 0.10 --scale-ord-margin 0.50 --scale-ord-class-weights 1,1,2
  train_variant event_only "${seed}" \
    --event-aux-weight 0.5 --event-aux-score-mode product
done

echo "[p2-final-objective] audit complete matrix"
"${PYTHON_BIN}" segmentation-at-any-hardware-cost/scripts/summarization/summarize_p2_finalization.py \
  --runs-dir "${OUTPUT_DIR}/runs" \
  --expected-seeds "${SEEDS}" \
  --output-dir "${OUTPUT_DIR}/preflight/complete_matrix"

"${PYTHON_BIN}" segmentation-at-any-hardware-cost/scripts/summarization/aggregate_p2_runs.py \
  --output-dir "${OUTPUT_DIR}"

echo "[p2-final-objective] standard calibration"
"${PYTHON_BIN}" segmentation-at-any-hardware-cost/scripts/calibration/calibrate_p2_thresholds.py \
  --output-dir "${OUTPUT_DIR}" \
  --run-tag-regex "${RUN_REGEX}" \
  --thresholds "${THRESHOLDS}" \
  --max-background-fpr "${TARGET_FPRS}" \
  --batch-size "${BATCH_SIZE}" \
  --topk-per-level 200 \
  --output-suffix _final_standard

echo "[p2-final-objective] external-background stress calibration"
"${PYTHON_BIN}" segmentation-at-any-hardware-cost/scripts/calibration/calibrate_p2_thresholds.py \
  --output-dir "${OUTPUT_DIR}" \
  --run-tag-regex "${RUN_REGEX}" \
  --background-manifest "${BACKGROUND_MANIFEST}" \
  --thresholds "${THRESHOLDS}" \
  --max-background-fpr "${TARGET_FPRS}" \
  --batch-size "${BATCH_SIZE}" \
  --topk-per-level 200 \
  --output-suffix _final_stress

echo "[p2-final-objective] FPR 0.10 per-class and failure diagnostics"
for run_json in "${OUTPUT_DIR}"/runs/*.json; do
  "${PYTHON_BIN}" segmentation-at-any-hardware-cost/scripts/audit/diagnose_p2_run.py \
    --output-dir "${OUTPUT_DIR}" \
    --checkpoint-dir "${OUTPUT_DIR}" \
    --run-json "${run_json}" \
    --split test \
    --threshold-source calibrated \
    --calibrated-thresholds "${OUTPUT_DIR}/calibrated_thresholds_final_standard.json" \
    --calibrated-target-fpr 0.10 \
    --artifact-suffix _final_fpr010 \
    --batch-size "${BATCH_SIZE}"
done

echo "[p2-final-objective] predeclared internal selection"
"${PYTHON_BIN}" segmentation-at-any-hardware-cost/scripts/summarization/summarize_p2_finalization.py \
  --runs-dir "${OUTPUT_DIR}/runs" \
  --expected-seeds "${SEEDS}" \
  --standard-calibration "${OUTPUT_DIR}/calibrated_thresholds_final_standard.json" \
  --stress-calibration "${OUTPUT_DIR}/calibrated_thresholds_final_stress.json" \
  --diagnostics-dir "${OUTPUT_DIR}/diagnostics" \
  --target-fpr 0.10 \
  --output-dir "${OUTPUT_DIR}"

echo "[p2-final-objective] complete: ${OUTPUT_DIR}"
