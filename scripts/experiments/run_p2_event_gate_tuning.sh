#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-.venv/bin/python}"
EPOCHS="${EPOCHS:-10}"
BATCH_SIZE="${BATCH_SIZE:-16}"
NUM_WORKERS="${NUM_WORKERS:-0}"
PARAM_BUDGET="${PARAM_BUDGET:-500000}"
OUTPUT_DIR="${OUTPUT_DIR:-artifacts/segmentation-at-any-hardware-cost/p2_event_gate_tuning_dual_clean_candidate}"
SOURCE_DIR="${SOURCE_DIR:-artifacts/segmentation-at-any-hardware-cost/p2_hard_c1_ablation}"
HARD_CACHE="${HARD_CACHE:-datasets/interim/segmentation-at-any-hardware-cost/p2_c1_multimodal_dual_clean_candidate_v0}"
SEEDS="${SEEDS:-42 123}"
EVENT_AUX_WEIGHTS="${EVENT_AUX_WEIGHTS:-0.10 0.25 0.50}"
THRESHOLDS="${THRESHOLDS:-0.30,0.32,0.34,0.36,0.38,0.40,0.42,0.44,0.46,0.48,0.50,0.52,0.54,0.56,0.58,0.60}"
MAX_BACKGROUND_FPR="${MAX_BACKGROUND_FPR:-0.05}"
MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-p2-event-gate-tuning}"
export PYTHONPATH=.
export MPLCONFIGDIR

mkdir -p "$OUTPUT_DIR" "$OUTPUT_DIR/diagnostics" "$MPLCONFIGDIR"

if [[ ! -d "$SOURCE_DIR/runs" ]]; then
  echo "[event-gate] missing source runs: $SOURCE_DIR/runs" >&2
  exit 1
fi
if [[ ! -d "$HARD_CACHE" ]]; then
  echo "[event-gate] missing hard-C1 cache: $HARD_CACHE" >&2
  exit 1
fi

echo "[event-gate] unit tests"
"$PYTHON_BIN" -m pytest -q segmentation-at-any-hardware-cost/tests

echo "[event-gate] stage A: post-hoc score-mode sweep"
MODE_SPECS=(
  "none|none|0.50"
  "product|product|0.50"
  "sqrt_product|sqrt_product|0.50"
  "gate040|gate|0.40"
  "gate050|gate|0.50"
  "gate060|gate|0.60"
)

for spec in "${MODE_SPECS[@]}"; do
  IFS='|' read -r label mode gate_threshold <<< "$spec"
  echo "[event-gate] calibrate stage A ${label}"
  "$PYTHON_BIN" segmentation-at-any-hardware-cost/scripts/calibration/calibrate_p2_thresholds.py \
    --output-dir "$OUTPUT_DIR" \
    --runs-dir "$SOURCE_DIR/runs" \
    --checkpoint-dir "$SOURCE_DIR" \
    --run-tag-regex 'abl_c1_full_event_aux_s[0-9]+$' \
    --thresholds "$THRESHOLDS" \
    --max-background-fpr "$MAX_BACKGROUND_FPR" \
    --batch-size "$BATCH_SIZE" \
    --event-aux-score-mode-override "$mode" \
    --event-aux-gate-threshold-override "$gate_threshold" \
    --output-suffix "_stageA_${label}_fpr005"

  echo "[event-gate] diagnose stage A ${label}"
  for run_json in "$SOURCE_DIR"/runs/*abl_c1_full_event_aux_s*.json; do
    "$PYTHON_BIN" segmentation-at-any-hardware-cost/scripts/audit/diagnose_p2_run.py \
      --output-dir "$OUTPUT_DIR" \
      --checkpoint-dir "$SOURCE_DIR" \
      --run-json "$run_json" \
      --split test \
      --threshold-source calibrated \
      --calibrated-thresholds "$OUTPUT_DIR/calibrated_thresholds_stageA_${label}_fpr005.json" \
      --event-aux-score-mode-override "$mode" \
      --event-aux-gate-threshold-override "$gate_threshold" \
      --artifact-suffix "_stageA_${label}" \
      --batch-size "$BATCH_SIZE"
  done
done

echo "[event-gate] summarize stage A and select modes"
"$PYTHON_BIN" segmentation-at-any-hardware-cost/scripts/summarization/summarize_p2_event_gate_tuning.py \
  --output-dir "$OUTPUT_DIR" \
  --source-summary "$SOURCE_DIR/hard_c1_ablation_summary.json"

mapfile -t SELECTED_MODES < <("$PYTHON_BIN" segmentation-at-any-hardware-cost/scripts/summarization/summarize_p2_event_gate_tuning.py \
  --output-dir "$OUTPUT_DIR" \
  --source-summary "$SOURCE_DIR/hard_c1_ablation_summary.json" \
  --select-shell)

if [[ "${#SELECTED_MODES[@]}" -eq 0 ]]; then
  echo "[event-gate] no stage A modes selected" >&2
  exit 1
fi

echo "[event-gate] selected modes:"
printf '[event-gate]   %s\n' "${SELECTED_MODES[@]}"

if [[ "${RUN_STAGE_B:-1}" == "0" ]]; then
  echo "[event-gate] RUN_STAGE_B=0, stopping after stage A"
  echo "[event-gate] complete: $OUTPUT_DIR"
  exit 0
fi

if [[ "${P2_ALLOW_CPU:-0}" == "1" ]]; then
  echo "[event-gate] gpu preflight: CPU override enabled via P2_ALLOW_CPU=1"
  "$PYTHON_BIN" segmentation-at-any-hardware-cost/scripts/audit/check_gpu_access.py || true
else
  echo "[event-gate] gpu preflight: requiring CUDA for stage B training"
  "$PYTHON_BIN" segmentation-at-any-hardware-cost/scripts/audit/check_gpu_access.py --require-cuda
fi

echo "[event-gate] stage B: selected retraining"
for seed in $SEEDS; do
  for selected in "${SELECTED_MODES[@]}"; do
    IFS='|' read -r label mode gate_threshold <<< "$selected"
    for weight in $EVENT_AUX_WEIGHTS; do
      case "$weight" in
        0.10) weight_label="w010" ;;
        0.25) weight_label="w025" ;;
        0.50) weight_label="w050" ;;
        *) weight_label="w${weight//./}" ;;
      esac
      run_label="${weight_label}_${label}"
      echo "[event-gate] train ${run_label} seed ${seed}"
      "$PYTHON_BIN" segmentation-at-any-hardware-cost/scripts/training/train_p2_detection.py \
        --data-dir "$HARD_CACHE" \
        --output-dir "$OUTPUT_DIR" \
        --channels all \
        --epochs "$EPOCHS" \
        --batch-size "$BATCH_SIZE" \
        --num-workers "$NUM_WORKERS" \
        --param-budget "$PARAM_BUDGET" \
        --event-aux-weight "$weight" \
        --event-aux-score-mode "$mode" \
        --event-aux-gate-threshold "$gate_threshold" \
        --seed "$seed" \
        --run-id "event_gate_${run_label}_s${seed}"
    done
  done
done

echo "[event-gate] aggregate stage B"
"$PYTHON_BIN" segmentation-at-any-hardware-cost/scripts/summarization/aggregate_p2_runs.py --output-dir "$OUTPUT_DIR"

echo "[event-gate] calibrate stage B"
"$PYTHON_BIN" segmentation-at-any-hardware-cost/scripts/calibration/calibrate_p2_thresholds.py \
  --output-dir "$OUTPUT_DIR" \
  --thresholds "$THRESHOLDS" \
  --max-background-fpr "$MAX_BACKGROUND_FPR" \
  --batch-size "$BATCH_SIZE" \
  --output-suffix _stageB_fpr005

echo "[event-gate] diagnose stage B"
for run_json in "$OUTPUT_DIR"/runs/*.json; do
  "$PYTHON_BIN" segmentation-at-any-hardware-cost/scripts/audit/diagnose_p2_run.py \
    --output-dir "$OUTPUT_DIR" \
    --run-json "$run_json" \
    --split test \
    --threshold-source calibrated \
    --calibrated-thresholds "$OUTPUT_DIR/calibrated_thresholds_stageB_fpr005.json" \
    --batch-size "$BATCH_SIZE"
done

echo "[event-gate] final summary"
"$PYTHON_BIN" segmentation-at-any-hardware-cost/scripts/summarization/summarize_p2_event_gate_tuning.py \
  --output-dir "$OUTPUT_DIR" \
  --source-summary "$SOURCE_DIR/hard_c1_ablation_summary.json"

echo "[event-gate] complete: $OUTPUT_DIR"
