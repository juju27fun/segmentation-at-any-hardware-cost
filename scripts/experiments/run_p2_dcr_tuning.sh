#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-.venv/bin/python}"
OUTPUT_DIR="${OUTPUT_DIR:-artifacts/segmentation-at-any-hardware-cost/p2_dcr_tuning_dual_clean_candidate}"
SOURCE_DIR="${SOURCE_DIR:-artifacts/segmentation-at-any-hardware-cost/p2_event_gate_tuning}"
RUN_JSON="${RUN_JSON:-$SOURCE_DIR/runs/tcn1d-fcos-p2-seed42-event_gate_w010_product_s42.json}"
DCR_RUN_JSONS="${DCR_RUN_JSONS:-$SOURCE_DIR/runs/tcn1d-fcos-p2-seed42-event_gate_w010_product_s42.json $SOURCE_DIR/runs/tcn1d-fcos-p2-seed123-event_gate_w010_product_s123.json}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-$SOURCE_DIR}"
HARD_CACHE="${HARD_CACHE:-datasets/interim/segmentation-at-any-hardware-cost/p2_c1_multimodal_dual_clean_candidate_v0}"
BATCH_SIZE="${BATCH_SIZE:-16}"
DCR_BATCH_SIZE="${DCR_BATCH_SIZE:-64}"
EPOCHS="${EPOCHS:-10}"
NUM_WORKERS="${NUM_WORKERS:-0}"
PARAM_BUDGET="${PARAM_BUDGET:-500000}"
SEEDS="${SEEDS:-42 123}"
CROP_LEN="${CROP_LEN:-512}"
CONTEXT="${CONTEXT:-1.5}"
MIN_SCORE="${MIN_SCORE:-0.30}"
SMOKE_MAX_PROPOSALS="${SMOKE_MAX_PROPOSALS:-96}"
MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-p2-dcr-tuning}"
export PYTHONPATH=.
export MPLCONFIGDIR

mkdir -p "$OUTPUT_DIR" "$MPLCONFIGDIR"

echo "[dcr] unit tests"
"$PYTHON_BIN" -m pytest -q segmentation-at-any-hardware-cost/tests/test_p2_dcr.py

echo "[dcr] stage A CPU smoke"
"$PYTHON_BIN" segmentation-at-any-hardware-cost/scripts/data/build_p2_dcr_dataset.py \
  --run-json "$RUN_JSON" \
  --checkpoint-dir "$CHECKPOINT_DIR" \
  --output-dir "$OUTPUT_DIR/smoke_dataset" \
  --splits train val \
  --min-score "$MIN_SCORE" \
  --context "$CONTEXT" \
  --crop-len "$CROP_LEN" \
  --batch-size "$BATCH_SIZE" \
  --max-proposals "$SMOKE_MAX_PROPOSALS"

"$PYTHON_BIN" segmentation-at-any-hardware-cost/scripts/training/train_p2_dcr_classifier.py \
  --dataset-dir "$OUTPUT_DIR/smoke_dataset" \
  --output-dir "$OUTPUT_DIR/smoke" \
  --epochs 1 \
  --max-steps 2 \
  --batch-size 16 \
  --balanced-sampler

"$PYTHON_BIN" segmentation-at-any-hardware-cost/scripts/calibration/apply_p2_dcr_refinement.py \
  --run-json "$RUN_JSON" \
  --checkpoint-dir "$CHECKPOINT_DIR" \
  --dcr-checkpoint "$OUTPUT_DIR/smoke/p2_dcr_classifier_best.pth" \
  --output-dir "$OUTPUT_DIR/smoke" \
  --split val \
  --min-score "$MIN_SCORE" \
  --context "$CONTEXT" \
  --crop-len "$CROP_LEN" \
  --batch-size "$BATCH_SIZE"

if [[ "${RUN_STAGE_B:-0}" == "0" ]]; then
  echo "[dcr] RUN_STAGE_B=0, stopping after smoke"
  echo "[dcr] complete: $OUTPUT_DIR"
  exit 0
fi

if [[ "${P2_ALLOW_CPU:-0}" == "1" ]]; then
  "$PYTHON_BIN" segmentation-at-any-hardware-cost/scripts/audit/check_gpu_access.py || true
else
  "$PYTHON_BIN" segmentation-at-any-hardware-cost/scripts/audit/check_gpu_access.py --require-cuda
fi

echo "[dcr] stage B full DCR dataset"
"$PYTHON_BIN" segmentation-at-any-hardware-cost/scripts/data/build_p2_dcr_dataset.py \
  --run-json "$RUN_JSON" \
  --checkpoint-dir "$CHECKPOINT_DIR" \
  --output-dir "$OUTPUT_DIR/dataset" \
  --splits train val \
  --min-score "$MIN_SCORE" \
  --context "$CONTEXT" \
  --crop-len "$CROP_LEN" \
  --batch-size "$BATCH_SIZE"

"$PYTHON_BIN" segmentation-at-any-hardware-cost/scripts/training/train_p2_dcr_classifier.py \
  --dataset-dir "$OUTPUT_DIR/dataset" \
  --output-dir "$OUTPUT_DIR" \
  --epochs "${DCR_EPOCHS:-10}" \
  --batch-size "$DCR_BATCH_SIZE" \
  --balanced-sampler

echo "[dcr] evaluate DCR variants"
EVENT_THRESHOLDS="${DCR_EVENT_THRESHOLDS:-${DCR_BACKGROUND_THRESHOLDS:-0.30 0.60 0.65}}"
for eval_run_json in $DCR_RUN_JSONS; do
  for bg in $EVENT_THRESHOLDS; do
    for margin in ${DCR_CLASS_MARGINS:-0.30}; do
      "$PYTHON_BIN" segmentation-at-any-hardware-cost/scripts/calibration/apply_p2_dcr_refinement.py \
        --run-json "$eval_run_json" \
        --checkpoint-dir "$CHECKPOINT_DIR" \
        --dcr-checkpoint "$OUTPUT_DIR/p2_dcr_classifier_best.pth" \
        --output-dir "$OUTPUT_DIR" \
        --split test \
        --min-score "$MIN_SCORE" \
        --context "$CONTEXT" \
        --crop-len "$CROP_LEN" \
        --batch-size "$BATCH_SIZE" \
        --background-threshold "$bg" \
        --class-conf-threshold "${DCR_CLASS_CONF_THRESHOLD:-0.45}" \
        --class-margin "$margin" \
        --calibrate-on-val \
        --thresholds "${DCR_SCORE_THRESHOLDS:-0.20,0.24,0.28,0.30,0.32,0.34,0.35,0.36,0.38,0.40,0.42,0.44,0.46,0.48,0.50}" \
        --max-background-fpr "${MAX_BACKGROUND_FPR:-0.05}"
    done
  done
done

echo "[dcr] event-class aux baseline diagnostics"
if [[ "${RUN_EVENT_CLASS_BASELINE:-1}" == "1" ]]; then
  for seed in $SEEDS; do
    "$PYTHON_BIN" segmentation-at-any-hardware-cost/scripts/training/train_p2_detection.py \
      --data-dir "$HARD_CACHE" \
      --output-dir "$OUTPUT_DIR/event_class_aux_baseline" \
      --channels all \
      --epochs "$EPOCHS" \
      --batch-size "$BATCH_SIZE" \
      --num-workers "$NUM_WORKERS" \
      --param-budget "$PARAM_BUDGET" \
      --event-class-aux-weight "${EVENT_CLASS_AUX_WEIGHT:-0.10}" \
      --event-class-aux-score-mode sqrt_product \
      --seed "$seed" \
      --run-id "event_class_aux_s${seed}"
  done
  "$PYTHON_BIN" segmentation-at-any-hardware-cost/scripts/summarization/aggregate_p2_runs.py --output-dir "$OUTPUT_DIR/event_class_aux_baseline"
  "$PYTHON_BIN" segmentation-at-any-hardware-cost/scripts/calibration/calibrate_p2_thresholds.py \
    --output-dir "$OUTPUT_DIR/event_class_aux_baseline" \
    --thresholds "${THRESHOLDS:-0.30,0.32,0.34,0.36,0.38,0.40,0.42,0.44,0.46,0.48,0.50,0.52,0.54,0.56,0.58,0.60}" \
    --max-background-fpr "${MAX_BACKGROUND_FPR:-0.05}" \
    --batch-size "$BATCH_SIZE" \
    --output-suffix _fpr005
fi

for run_json in "$OUTPUT_DIR"/event_class_aux_baseline/runs/*.json; do
  [[ -f "$run_json" ]] || continue
  "$PYTHON_BIN" segmentation-at-any-hardware-cost/scripts/audit/diagnose_p2_run.py \
    --output-dir "$OUTPUT_DIR/event_class_aux_baseline" \
    --checkpoint-dir "$OUTPUT_DIR/event_class_aux_baseline" \
    --run-json "$run_json" \
    --split test \
    --threshold-source calibrated \
    --calibrated-thresholds "$OUTPUT_DIR/event_class_aux_baseline/calibrated_thresholds_fpr005.json" \
    --event-class-aux-score-mode-override sqrt_product \
    --batch-size "$BATCH_SIZE"
done

"$PYTHON_BIN" segmentation-at-any-hardware-cost/scripts/summarization/summarize_p2_dcr_tuning.py \
  --output-dir "$OUTPUT_DIR" \
  --extra-diagnostics "$OUTPUT_DIR/event_class_aux_baseline/diagnostics" \
    artifacts/segmentation-at-any-hardware-cost/p2_event_gate_tuning/diagnostics \
    artifacts/segmentation-at-any-hardware-cost/p2_class_disambiguation_tuning/diagnostics \
    artifacts/segmentation-at-any-hardware-cost/p2_hard_c1_ablation/diagnostics

echo "[dcr] complete: $OUTPUT_DIR"
