#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
WORKSPACE_DIR="$(cd "${PROJECT_DIR}/.." && pwd)"
cd "${WORKSPACE_DIR}"

PYTHON_BIN="${PYTHON_BIN:-.venv/bin/python}"
HARD_CACHE="${HARD_CACHE:-datasets/interim/segmentation-at-any-hardware-cost/p2_c1_multimodal_dual_clean_jupyter_gain_composition_strong_v1}"
FACTORIAL_DIR="${FACTORIAL_DIR:-artifacts/segmentation-at-any-hardware-cost/p2_final_objective_factorial_e10}"
OUTPUT_DIR="${OUTPUT_DIR:-artifacts/segmentation-at-any-hardware-cost/p2_final_confirmation_e10}"
BACKGROUND_MANIFEST="${BACKGROUND_MANIFEST:-artifacts/cross-project/reports/background_stress_pool_audit_20260709/background_stress_candidates.csv}"
BASE_SEEDS="${BASE_SEEDS:-7 42 123}"
NEW_SEEDS="${NEW_SEEDS:-11 99}"
ALL_SEEDS="${ALL_SEEDS:-7 11 42 99 123}"
EPOCHS="${EPOCHS:-10}"
BATCH_SIZE="${BATCH_SIZE:-16}"
NUM_WORKERS="${NUM_WORKERS:-2}"
PARAM_BUDGET="${PARAM_BUDGET:-500000}"
THRESHOLDS="${THRESHOLDS:-0.01,0.02,0.03,0.04,0.05,0.06,0.08,0.1,0.15,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9}"
TARGET_FPRS="${TARGET_FPRS:-0.01,0.05,0.10}"
MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-p2-final-confirm-${SLURM_JOB_ID:-manual}}"
export MPLCONFIGDIR

SELECTION_JSON="${FACTORIAL_DIR}/final_objective_selection.json"
test -f "${SELECTION_JSON}"
selected="$(${PYTHON_BIN} -c 'import json,sys; print(json.load(open(sys.argv[1], encoding="utf-8"))["selected_variant"])' "${SELECTION_JSON}")"
comparator="$(${PYTHON_BIN} -c 'import json,sys; print(json.load(open(sys.argv[1], encoding="utf-8"))["comparator_variant"])' "${SELECTION_JSON}")"
if [[ -z "${selected}" || -z "${comparator}" || "${selected}" == "None" || "${comparator}" == "None" ]]; then
  echo "[p2-final-confirm] matrix did not select two candidates" >&2
  exit 2
fi
if [[ "${selected}" == "${comparator}" ]]; then
  echo "[p2-final-confirm] selected candidate and comparator must differ" >&2
  exit 2
fi

variants="${selected},${comparator}"
mkdir -p "${OUTPUT_DIR}/runs" "${OUTPUT_DIR}/preflight" "${MPLCONFIGDIR}"

echo "[p2-final-confirm] selected=${selected} comparator=${comparator}"
"${PYTHON_BIN}" segmentation-at-any-hardware-cost/scripts/audit/check_gpu_access.py \
  --require-cuda \
  --json-out "${OUTPUT_DIR}/preflight/gpu.json"
"${PYTHON_BIN}" segmentation-at-any-hardware-cost/scripts/data/verify_feature_cache.py --root "${HARD_CACHE}"
"${PYTHON_BIN}" -m pytest -q segmentation-at-any-hardware-cost/tests

source_tag() {
  local variant="$1"
  local seed="$2"
  if [[ "${variant}" == "scale_event" ]]; then
    local retained="tcn1d-fcos-p2-seed${seed}-abl_c1_raw_s${seed}"
    if [[ -f "${FACTORIAL_DIR}/runs/${retained}.json" ]]; then
      echo "${retained}"
      return
    fi
  fi
  echo "tcn1d-fcos-p2-seed${seed}-final_obj_${variant}_s${seed}"
}

for variant in "${selected}" "${comparator}"; do
  for seed in ${BASE_SEEDS}; do
    tag="$(source_tag "${variant}" "${seed}")"
    test -f "${FACTORIAL_DIR}/runs/${tag}.json"
    test -f "${FACTORIAL_DIR}/${tag}_best.pth"
    if [[ ! -f "${OUTPUT_DIR}/runs/${tag}.json" ]]; then
      cp "${FACTORIAL_DIR}/runs/${tag}.json" "${OUTPUT_DIR}/runs/${tag}.json"
    fi
    if [[ ! -f "${OUTPUT_DIR}/${tag}_best.pth" ]]; then
      cp "${FACTORIAL_DIR}/${tag}_best.pth" "${OUTPUT_DIR}/${tag}_best.pth"
    fi
  done
done

train_variant() {
  local variant="$1"
  local seed="$2"
  local run_id="final_obj_${variant}_s${seed}"
  local tag="tcn1d-fcos-p2-seed${seed}-${run_id}"
  if [[ -f "${OUTPUT_DIR}/runs/${tag}.json" && -f "${OUTPUT_DIR}/${tag}_best.pth" ]]; then
    echo "[p2-final-confirm] reuse complete ${variant} seed ${seed}"
    return
  fi
  args=()
  case "${variant}" in
    plain)
      ;;
    scale_only)
      args+=(--lambda-scale-ord 0.10 --scale-ord-margin 0.50 --scale-ord-class-weights 1,1,2)
      ;;
    event_only)
      args+=(--event-aux-weight 0.5 --event-aux-score-mode product)
      ;;
    scale_event)
      args+=(
        --lambda-scale-ord 0.10 --scale-ord-margin 0.50 --scale-ord-class-weights 1,1,2
        --event-aux-weight 0.5 --event-aux-score-mode product
      )
      ;;
    *)
      echo "[p2-final-confirm] unknown frozen variant: ${variant}" >&2
      exit 2
      ;;
  esac
  echo "[p2-final-confirm] train ${variant} seed ${seed}"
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
    "${args[@]}"
}

for variant in "${selected}" "${comparator}"; do
  for seed in ${NEW_SEEDS}; do
    train_variant "${variant}" "${seed}"
  done
done

"${PYTHON_BIN}" segmentation-at-any-hardware-cost/scripts/summarization/summarize_p2_finalization.py \
  --runs-dir "${OUTPUT_DIR}/runs" \
  --expected-seeds "${ALL_SEEDS}" \
  --expected-variants "${variants}" \
  --output-dir "${OUTPUT_DIR}/preflight/complete_confirmation"

"${PYTHON_BIN}" segmentation-at-any-hardware-cost/scripts/summarization/aggregate_p2_runs.py \
  --output-dir "${OUTPUT_DIR}"

"${PYTHON_BIN}" segmentation-at-any-hardware-cost/scripts/calibration/calibrate_p2_thresholds.py \
  --output-dir "${OUTPUT_DIR}" \
  --thresholds "${THRESHOLDS}" \
  --max-background-fpr "${TARGET_FPRS}" \
  --batch-size "${BATCH_SIZE}" \
  --topk-per-level 200 \
  --output-suffix _final_standard

"${PYTHON_BIN}" segmentation-at-any-hardware-cost/scripts/calibration/calibrate_p2_thresholds.py \
  --output-dir "${OUTPUT_DIR}" \
  --background-manifest "${BACKGROUND_MANIFEST}" \
  --thresholds "${THRESHOLDS}" \
  --max-background-fpr "${TARGET_FPRS}" \
  --batch-size "${BATCH_SIZE}" \
  --topk-per-level 200 \
  --output-suffix _final_stress

echo "[p2-final-confirm] FPR 0.10 per-class and failure diagnostics"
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

"${PYTHON_BIN}" segmentation-at-any-hardware-cost/scripts/summarization/summarize_p2_finalization.py \
  --runs-dir "${OUTPUT_DIR}/runs" \
  --expected-seeds "${ALL_SEEDS}" \
  --expected-variants "${variants}" \
  --standard-calibration "${OUTPUT_DIR}/calibrated_thresholds_final_standard.json" \
  --stress-calibration "${OUTPUT_DIR}/calibrated_thresholds_final_stress.json" \
  --diagnostics-dir "${OUTPUT_DIR}/diagnostics" \
  --target-fpr 0.10 \
  --output-dir "${OUTPUT_DIR}"

echo "[p2-final-confirm] complete: ${OUTPUT_DIR}"
