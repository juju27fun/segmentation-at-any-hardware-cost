#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-.venv/bin/python}"
EPOCHS="${EPOCHS:-3}"
BATCH_SIZE="${BATCH_SIZE:-16}"
NUM_WORKERS="${NUM_WORKERS:-0}"
PARAM_BUDGET="${PARAM_BUDGET:-500000}"
OUTPUT_DIR="${OUTPUT_DIR:-artifacts/segmentation-at-any-hardware-cost/p2_missed_long_recovery_screen_dual_clean_candidate}"
GATE_DIR="${GATE_DIR:-artifacts/segmentation-at-any-hardware-cost/gate_missed_long_recovery_dual_clean_candidate}"
HARD_SOURCE="${HARD_SOURCE:-datasets/processed/particles2snr-f-dual-clean-c1-yolo-3class/v1}"
BACKGROUND_SOURCE="${BACKGROUND_SOURCE:-datasets/processed/noise/v1}"
REFERENCE_CACHE="${REFERENCE_CACHE:-datasets/interim/segmentation-at-any-hardware-cost/p2_c1_multimodal_dual_clean_gain_composition_strong_v0}"
LONG_CACHE="${LONG_CACHE:-datasets/interim/segmentation-at-any-hardware-cost/p2_c1_multimodal_dual_clean_gain_composition_long_recovery_v0}"
REFERENCE_AUG_CONFIG="${REFERENCE_AUG_CONFIG:-segmentation-at-any-hardware-cost/configs/p2_augmentation_gain_composition_strong_candidate.yaml}"
LONG_AUG_CONFIG="${LONG_AUG_CONFIG:-segmentation-at-any-hardware-cost/configs/p2_augmentation_gain_composition_long_recovery_candidate.yaml}"
SEEDS="${SEEDS:-42 123}"
THRESHOLDS="${THRESHOLDS:-0.30,0.32,0.34,0.36,0.38,0.40,0.42,0.44,0.46,0.48,0.50,0.52,0.54,0.56,0.58,0.60}"
DURATION_THRESHOLDS="${DURATION_THRESHOLDS:-0.30,0.34,0.38,0.42,0.46,0.50,0.54,0.58,0.60}"
MAX_BACKGROUND_FPR="${MAX_BACKGROUND_FPR:-0.05}"
MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-p2-missed-long-recovery}"
RUN_LONG_AUG="${RUN_LONG_AUG:-1}"
export PYTHONPATH=.
export MPLCONFIGDIR

mkdir -p "$OUTPUT_DIR" "$OUTPUT_DIR/diagnostics" "$GATE_DIR" "$MPLCONFIGDIR"

if [[ "${P2_ALLOW_CPU:-0}" == "1" ]]; then
  echo "[missed-long] gpu preflight: CPU override enabled via P2_ALLOW_CPU=1"
  "$PYTHON_BIN" segmentation-at-any-hardware-cost/scripts/audit/check_gpu_access.py --json-out "$GATE_DIR/gpu_preflight_missed_long_recovery.json" || true
else
  echo "[missed-long] gpu preflight: requiring CUDA"
  "$PYTHON_BIN" segmentation-at-any-hardware-cost/scripts/audit/check_gpu_access.py \
    --require-cuda \
    --json-out "$GATE_DIR/gpu_preflight_missed_long_recovery.json"
fi

if [[ ! -f "$REFERENCE_CACHE/feature_cache_audit.json" ]]; then
  echo "[missed-long] build reference gain+composition cache"
  "$PYTHON_BIN" segmentation-at-any-hardware-cost/scripts/data/build_feature_cache.py \
    --source "$HARD_SOURCE" \
    --output "$REFERENCE_CACHE" \
    --config segmentation-at-any-hardware-cost/configs/p2_v0_tcn_fcos_multimodal.yaml \
    --background-source "$BACKGROUND_SOURCE" \
    --background-fraction 0.20 \
    --augmentation-config "$REFERENCE_AUG_CONFIG" \
    --augmentation-variants-per-sample 1 \
    --augmentation-seed 42 \
    --visual-audit-samples 12 \
    --overwrite
fi

echo "[missed-long] verify reference cache"
"$PYTHON_BIN" segmentation-at-any-hardware-cost/scripts/data/verify_feature_cache.py --root "$REFERENCE_CACHE"

if [[ "$RUN_LONG_AUG" == "1" ]]; then
  if [[ ! -f "$LONG_CACHE/feature_cache_audit.json" ]]; then
    echo "[missed-long] build long-recovery cache"
    "$PYTHON_BIN" segmentation-at-any-hardware-cost/scripts/data/build_feature_cache.py \
      --source "$HARD_SOURCE" \
      --output "$LONG_CACHE" \
      --config segmentation-at-any-hardware-cost/configs/p2_v0_tcn_fcos_multimodal.yaml \
      --background-source "$BACKGROUND_SOURCE" \
      --background-fraction 0.20 \
      --augmentation-config "$LONG_AUG_CONFIG" \
      --augmentation-variants-per-sample 1 \
      --augmentation-seed 42 \
      --visual-audit-samples 12 \
      --overwrite
  fi
  echo "[missed-long] verify long-recovery cache"
  "$PYTHON_BIN" segmentation-at-any-hardware-cost/scripts/data/verify_feature_cache.py --root "$LONG_CACHE"
fi

echo "[missed-long] focused tests"
"$PYTHON_BIN" -m pytest -q \
  segmentation-at-any-hardware-cost/tests/test_p2_thresholding.py \
  segmentation-at-any-hardware-cost/tests/test_p2_ablation_summary.py \
  segmentation-at-any-hardware-cost/tests/test_p2_augmentation.py

train_candidate() {
  local label="$1"
  local seed="$2"
  local cache="$3"
  shift 3
  echo "[missed-long] train ${label} seed ${seed}"
  "$PYTHON_BIN" segmentation-at-any-hardware-cost/scripts/training/train_p2_detection.py \
    --data-dir "$cache" \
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

for seed in $SEEDS; do
  train_candidate "gain_composition_reference" "$seed" "$REFERENCE_CACHE"
  train_candidate "weak_aux_w010_product" "$seed" "$REFERENCE_CACHE" \
    --event-aux-weight 0.10
  train_candidate "weak_aux_sqrt_score" "$seed" "$REFERENCE_CACHE" \
    --event-aux-score-mode sqrt_product
  train_candidate "no_aux_score" "$seed" "$REFERENCE_CACHE" \
    --event-aux-score-mode none
  train_candidate "long_sampler" "$seed" "$REFERENCE_CACHE" \
    --long-event-sample-weight 2.0 \
    --long-event-min-width 0.50
  if [[ "$RUN_LONG_AUG" == "1" ]]; then
    train_candidate "long_aug_low_stretch" "$seed" "$LONG_CACHE"
  fi
done

echo "[missed-long] aggregate"
"$PYTHON_BIN" segmentation-at-any-hardware-cost/scripts/summarization/aggregate_p2_runs.py --output-dir "$OUTPUT_DIR"

echo "[missed-long] global calibration"
"$PYTHON_BIN" segmentation-at-any-hardware-cost/scripts/calibration/calibrate_p2_thresholds.py \
  --output-dir "$OUTPUT_DIR" \
  --thresholds "$THRESHOLDS" \
  --max-background-fpr "$MAX_BACKGROUND_FPR" \
  --batch-size "$BATCH_SIZE" \
  --output-suffix _missed_global_fpr005

echo "[missed-long] global diagnostics"
for run_json in "$OUTPUT_DIR"/runs/*.json; do
  "$PYTHON_BIN" segmentation-at-any-hardware-cost/scripts/audit/diagnose_p2_run.py \
    --output-dir "$OUTPUT_DIR" \
    --run-json "$run_json" \
    --split test \
    --threshold-source calibrated \
    --calibrated-thresholds "$OUTPUT_DIR/calibrated_thresholds_missed_global_fpr005.json" \
    --artifact-suffix _missed_global_fpr005 \
    --batch-size "$BATCH_SIZE"
done

echo "[missed-long] duration-bin calibration"
"$PYTHON_BIN" segmentation-at-any-hardware-cost/scripts/calibration/calibrate_p2_duration_thresholds.py \
  --output-dir "$OUTPUT_DIR" \
  --thresholds "$DURATION_THRESHOLDS" \
  --max-background-fpr "$MAX_BACKGROUND_FPR" \
  --batch-size "$BATCH_SIZE" \
  --output-suffix _missed_duration_fpr005

echo "[missed-long] duration-bin diagnostics"
for run_json in "$OUTPUT_DIR"/runs/*.json; do
  "$PYTHON_BIN" segmentation-at-any-hardware-cost/scripts/audit/diagnose_p2_run.py \
    --output-dir "$OUTPUT_DIR" \
    --run-json "$run_json" \
    --split test \
    --threshold-source duration_calibrated \
    --duration-calibrated-thresholds "$OUTPUT_DIR/duration_calibrated_thresholds_missed_duration_fpr005.json" \
    --artifact-suffix _missed_duration_fpr005 \
    --batch-size "$BATCH_SIZE"
done

echo "[missed-long] summarize fixed-FPR screen"
"$PYTHON_BIN" segmentation-at-any-hardware-cost/scripts/summarization/summarize_p2_augmentation_calibration.py \
  --output-dir "$OUTPUT_DIR" \
  --calibration-glob 'calibrated_thresholds_missed_*_fpr005.json' \
  --baseline-candidate gain_composition_reference_global

echo "[missed-long] complete: $OUTPUT_DIR"
