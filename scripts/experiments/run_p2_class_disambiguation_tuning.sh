#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-.venv/bin/python}"
EPOCHS="${EPOCHS:-10}"
BATCH_SIZE="${BATCH_SIZE:-16}"
NUM_WORKERS="${NUM_WORKERS:-0}"
PARAM_BUDGET="${PARAM_BUDGET:-500000}"
OUTPUT_DIR="${OUTPUT_DIR:-artifacts/segmentation-at-any-hardware-cost/p2_class_disambiguation_tuning_dual_clean_candidate}"
SOURCE_DIR="${SOURCE_DIR:-artifacts/segmentation-at-any-hardware-cost/p2_event_gate_tuning}"
HARD_CACHE="${HARD_CACHE:-datasets/interim/segmentation-at-any-hardware-cost/p2_c1_multimodal_dual_clean_candidate_v0}"
SEEDS="${SEEDS:-42 123}"
EVENT_CLASS_AUX_WEIGHTS="${EVENT_CLASS_AUX_WEIGHTS:-0.05 0.10 0.25}"
PER_CLASS_THRESHOLDS="${PER_CLASS_THRESHOLDS:-0.30,0.34,0.38,0.42,0.46,0.50,0.54,0.58,0.62}"
MAX_BACKGROUND_FPR="${MAX_BACKGROUND_FPR:-0.05}"
MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-p2-class-disambiguation}"
export PYTHONPATH=.
export MPLCONFIGDIR

mkdir -p "$OUTPUT_DIR" "$OUTPUT_DIR/diagnostics" "$MPLCONFIGDIR"

if [[ ! -d "$SOURCE_DIR/runs" ]]; then
  echo "[class-disambig] missing source runs: $SOURCE_DIR/runs" >&2
  exit 1
fi
if [[ ! -d "$HARD_CACHE" ]]; then
  echo "[class-disambig] missing hard-C1 cache: $HARD_CACHE" >&2
  exit 1
fi

echo "[class-disambig] unit tests"
"$PYTHON_BIN" -m pytest -q segmentation-at-any-hardware-cost/tests

echo "[class-disambig] stage A: per-class calibration on existing w010_product"
"$PYTHON_BIN" segmentation-at-any-hardware-cost/scripts/calibration/calibrate_p2_per_class_thresholds.py \
  --output-dir "$OUTPUT_DIR" \
  --runs-dir "$SOURCE_DIR/runs" \
  --checkpoint-dir "$SOURCE_DIR" \
  --run-tag-regex 'event_gate_w010_product_s[0-9]+$' \
  --thresholds "$PER_CLASS_THRESHOLDS" \
  --max-background-fpr "$MAX_BACKGROUND_FPR" \
  --batch-size "$BATCH_SIZE" \
  --output-prefix per_class_thresholds_stageA_w010_fpr005

echo "[class-disambig] diagnose stage A"
for run_json in "$SOURCE_DIR"/runs/*event_gate_w010_product_s*.json; do
  "$PYTHON_BIN" segmentation-at-any-hardware-cost/scripts/audit/diagnose_p2_run.py \
    --output-dir "$OUTPUT_DIR" \
    --checkpoint-dir "$SOURCE_DIR" \
    --run-json "$run_json" \
    --split test \
    --threshold-source per_class_calibrated \
    --per-class-calibrated-thresholds "$OUTPUT_DIR/per_class_thresholds_stageA_w010_fpr005.json" \
    --artifact-suffix "_stageA_w010" \
    --batch-size "$BATCH_SIZE"
done

echo "[class-disambig] summarize stage A"
"$PYTHON_BIN" segmentation-at-any-hardware-cost/scripts/summarization/summarize_p2_class_disambiguation_tuning.py \
  --output-dir "$OUTPUT_DIR" \
  --event-gate-summary "$SOURCE_DIR/event_gate_tuning_summary.json"

if [[ "${RUN_STAGE_B:-1}" == "0" ]]; then
  echo "[class-disambig] RUN_STAGE_B=0, stopping after stage A"
  echo "[class-disambig] complete: $OUTPUT_DIR"
  exit 0
fi

if [[ "${P2_ALLOW_CPU:-0}" == "1" ]]; then
  echo "[class-disambig] gpu preflight: CPU override enabled via P2_ALLOW_CPU=1"
  "$PYTHON_BIN" segmentation-at-any-hardware-cost/scripts/audit/check_gpu_access.py || true
else
  echo "[class-disambig] gpu preflight: requiring CUDA for stage B training"
  "$PYTHON_BIN" segmentation-at-any-hardware-cost/scripts/audit/check_gpu_access.py --require-cuda
fi

echo "[class-disambig] stage B: event-class auxiliary retraining"
for seed in $SEEDS; do
  for weight in $EVENT_CLASS_AUX_WEIGHTS; do
    case "$weight" in
      0.05) weight_label="w005" ;;
      0.10) weight_label="w010" ;;
      0.25) weight_label="w025" ;;
      *) weight_label="w${weight//./}" ;;
    esac
    echo "[class-disambig] train ${weight_label} seed ${seed}"
    "$PYTHON_BIN" segmentation-at-any-hardware-cost/scripts/training/train_p2_detection.py \
      --data-dir "$HARD_CACHE" \
      --output-dir "$OUTPUT_DIR" \
      --channels all \
      --epochs "$EPOCHS" \
      --batch-size "$BATCH_SIZE" \
      --num-workers "$NUM_WORKERS" \
      --param-budget "$PARAM_BUDGET" \
      --event-aux-weight 0.10 \
      --event-aux-score-mode product \
      --event-aux-gate-threshold 0.50 \
      --event-class-aux-weight "$weight" \
      --event-class-aux-score-mode none \
      --seed "$seed" \
      --run-id "classdisambig_${weight_label}_s${seed}"
  done
done

echo "[class-disambig] aggregate stage B"
"$PYTHON_BIN" segmentation-at-any-hardware-cost/scripts/summarization/aggregate_p2_runs.py --output-dir "$OUTPUT_DIR"

SCORE_MODES=(none sqrt_product product)
for mode in "${SCORE_MODES[@]}"; do
  label="class_${mode}"
  echo "[class-disambig] per-class calibrate stage B ${label}"
  "$PYTHON_BIN" segmentation-at-any-hardware-cost/scripts/calibration/calibrate_p2_per_class_thresholds.py \
    --output-dir "$OUTPUT_DIR" \
    --thresholds "$PER_CLASS_THRESHOLDS" \
    --max-background-fpr "$MAX_BACKGROUND_FPR" \
    --batch-size "$BATCH_SIZE" \
    --event-class-aux-score-mode-override "$mode" \
    --output-prefix "per_class_thresholds_stageB_${label}_fpr005"

  echo "[class-disambig] diagnose stage B ${label}"
  for run_json in "$OUTPUT_DIR"/runs/*.json; do
    "$PYTHON_BIN" segmentation-at-any-hardware-cost/scripts/audit/diagnose_p2_run.py \
      --output-dir "$OUTPUT_DIR" \
      --run-json "$run_json" \
      --split test \
      --threshold-source per_class_calibrated \
      --per-class-calibrated-thresholds "$OUTPUT_DIR/per_class_thresholds_stageB_${label}_fpr005.json" \
      --event-class-aux-score-mode-override "$mode" \
      --artifact-suffix "_stageB_${label}" \
      --batch-size "$BATCH_SIZE"
  done
done

echo "[class-disambig] final summary"
"$PYTHON_BIN" segmentation-at-any-hardware-cost/scripts/summarization/summarize_p2_class_disambiguation_tuning.py \
  --output-dir "$OUTPUT_DIR" \
  --event-gate-summary "$SOURCE_DIR/event_gate_tuning_summary.json"

echo "[class-disambig] complete: $OUTPUT_DIR"
