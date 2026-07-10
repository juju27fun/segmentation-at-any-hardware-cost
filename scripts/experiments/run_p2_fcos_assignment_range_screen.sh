#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-.venv/bin/python}"
EPOCHS="${EPOCHS:-3}"
BATCH_SIZE="${BATCH_SIZE:-16}"
NUM_WORKERS="${NUM_WORKERS:-0}"
PARAM_BUDGET="${PARAM_BUDGET:-500000}"
OUTPUT_DIR="${OUTPUT_DIR:-artifacts/segmentation-at-any-hardware-cost/p2_fcos_assignment_range_screen_dual_clean_candidate}"
GATE_DIR="${GATE_DIR:-artifacts/segmentation-at-any-hardware-cost/gate_fcos_assignment_range_screen_dual_clean_candidate}"
HARD_CACHE="${HARD_CACHE:-datasets/interim/segmentation-at-any-hardware-cost/p2_c1_multimodal_dual_clean_candidate_v0}"
SEEDS="${SEEDS:-42 123}"
THRESHOLDS="${THRESHOLDS:-0.30,0.32,0.34,0.36,0.38,0.40,0.42,0.44,0.46,0.48,0.50,0.52,0.54,0.56,0.58,0.60}"
DURATION_THRESHOLDS="${DURATION_THRESHOLDS:-0.30,0.34,0.38,0.42,0.46,0.50,0.54,0.58,0.60}"
MAX_BACKGROUND_FPR="${MAX_BACKGROUND_FPR:-0.05}"
MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-p2-fcos-assignment-range-screen}"
export PYTHONPATH=.
export MPLCONFIGDIR

mkdir -p "$OUTPUT_DIR" "$OUTPUT_DIR/diagnostics" "$OUTPUT_DIR/assignment_audits" "$GATE_DIR" "$MPLCONFIGDIR"

if [[ "${P2_ALLOW_CPU:-0}" == "1" ]]; then
  echo "[fcos-range] gpu preflight: CPU override enabled via P2_ALLOW_CPU=1"
  "$PYTHON_BIN" segmentation-at-any-hardware-cost/scripts/audit/check_gpu_access.py --json-out "$GATE_DIR/gpu_preflight_fcos_assignment_range_screen.json" || true
else
  echo "[fcos-range] gpu preflight: requiring CUDA"
  "$PYTHON_BIN" segmentation-at-any-hardware-cost/scripts/audit/check_gpu_access.py \
    --require-cuda \
    --json-out "$GATE_DIR/gpu_preflight_fcos_assignment_range_screen.json"
fi

echo "[fcos-range] verify cache"
"$PYTHON_BIN" segmentation-at-any-hardware-cost/scripts/data/verify_feature_cache.py --root "$HARD_CACHE"

echo "[fcos-range] focused tests"
"$PYTHON_BIN" -m pytest -q \
  segmentation-at-any-hardware-cost/tests/test_p2_thresholding.py \
  segmentation-at-any-hardware-cost/tests/test_p2_ablation_summary.py

audit_assignment() {
  local label="$1"
  local multipliers="$2"
  local args=()
  if [[ "$multipliers" != "none" ]]; then
    args+=(--range-multipliers "$multipliers")
  fi
  echo "[fcos-range] assignment audit ${label}"
  "$PYTHON_BIN" segmentation-at-any-hardware-cost/scripts/audit/inspect_p2_long_event_handling.py \
    --root "$HARD_CACHE" \
    --output-dir "$OUTPUT_DIR/assignment_audits/${label}" \
    "${args[@]}"
}

train_candidate() {
  local label="$1"
  local seed="$2"
  shift 2
  echo "[fcos-range] train ${label} seed ${seed}"
  "$PYTHON_BIN" segmentation-at-any-hardware-cost/scripts/training/train_p2_detection.py \
    --data-dir "$HARD_CACHE" \
    --output-dir "$OUTPUT_DIR" \
    --channels all \
    --epochs "$EPOCHS" \
    --batch-size "$BATCH_SIZE" \
    --num-workers "$NUM_WORKERS" \
    --param-budget "$PARAM_BUDGET" \
    --background-sample-weight 2 \
    --lambda-scale-ord 0.10 \
    --scale-ord-margin 0.50 \
    --scale-ord-class-weights 1,1,2 \
    --event-aux-weight 0.5 \
    --event-aux-score-mode product \
    --seed "$seed" \
    --run-id "stage3_${label}_s${seed}" \
    "$@"
}

audit_assignment "gain_composition_reference" "none"
audit_assignment "range_m32_48" "32,48"
audit_assignment "range_m24_32" "24,32"

for seed in $SEEDS; do
  train_candidate "gain_composition_reference" "$seed"
  train_candidate "range_m32_48" "$seed" --fcos-range-multipliers 32,48
  train_candidate "range_m24_32" "$seed" --fcos-range-multipliers 24,32
done

echo "[fcos-range] aggregate"
"$PYTHON_BIN" segmentation-at-any-hardware-cost/scripts/summarization/aggregate_p2_runs.py --output-dir "$OUTPUT_DIR"

echo "[fcos-range] global calibration"
"$PYTHON_BIN" segmentation-at-any-hardware-cost/scripts/calibration/calibrate_p2_thresholds.py \
  --output-dir "$OUTPUT_DIR" \
  --thresholds "$THRESHOLDS" \
  --max-background-fpr "$MAX_BACKGROUND_FPR" \
  --batch-size "$BATCH_SIZE" \
  --output-suffix _range_global_fpr005

echo "[fcos-range] global diagnostics"
for run_json in "$OUTPUT_DIR"/runs/*.json; do
  "$PYTHON_BIN" segmentation-at-any-hardware-cost/scripts/audit/diagnose_p2_run.py \
    --output-dir "$OUTPUT_DIR" \
    --run-json "$run_json" \
    --split test \
    --threshold-source calibrated \
    --calibrated-thresholds "$OUTPUT_DIR/calibrated_thresholds_range_global_fpr005.json" \
    --artifact-suffix _range_global_fpr005 \
    --batch-size "$BATCH_SIZE"
done

echo "[fcos-range] duration-bin calibration"
"$PYTHON_BIN" segmentation-at-any-hardware-cost/scripts/calibration/calibrate_p2_duration_thresholds.py \
  --output-dir "$OUTPUT_DIR" \
  --thresholds "$DURATION_THRESHOLDS" \
  --max-background-fpr "$MAX_BACKGROUND_FPR" \
  --batch-size "$BATCH_SIZE" \
  --output-suffix _range_duration_fpr005

echo "[fcos-range] duration-bin diagnostics"
for run_json in "$OUTPUT_DIR"/runs/*.json; do
  "$PYTHON_BIN" segmentation-at-any-hardware-cost/scripts/audit/diagnose_p2_run.py \
    --output-dir "$OUTPUT_DIR" \
    --run-json "$run_json" \
    --split test \
    --threshold-source duration_calibrated \
    --duration-calibrated-thresholds "$OUTPUT_DIR/duration_calibrated_thresholds_range_duration_fpr005.json" \
    --artifact-suffix _range_duration_fpr005 \
    --batch-size "$BATCH_SIZE"
done

echo "[fcos-range] summarize fixed-FPR screen"
"$PYTHON_BIN" segmentation-at-any-hardware-cost/scripts/summarization/summarize_p2_augmentation_calibration.py \
  --output-dir "$OUTPUT_DIR" \
  --calibration-glob 'calibrated_thresholds_range_*_fpr005.json' \
  --baseline-candidate gain_composition_reference_global

echo "[fcos-range] complete: $OUTPUT_DIR"
