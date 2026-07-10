#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-P0/venv/bin/python}"
EPOCHS="${EPOCHS:-10}"
BATCH_SIZE="${BATCH_SIZE:-16}"
NUM_WORKERS="${NUM_WORKERS:-0}"
PARAM_BUDGET="${PARAM_BUDGET:-500000}"
OUTPUT_DIR="${OUTPUT_DIR:-P2/results/p2_hard_c1_ablation_dual_clean_candidate}"
GATE_DIR="${GATE_DIR:-P2/results/gate_dual_clean_candidate}"
HARD_CACHE="${HARD_CACHE:-P2/data/p2_c1_multimodal_dual_clean_candidate_v0}"
HARD_SOURCE="${HARD_SOURCE:-P0/data/processed/dataset_Particles2SNR_F_dual_clean_candidate_c1_yolo_trainval}"
BACKGROUND_SOURCE="${BACKGROUND_SOURCE:-P0/data/processed/Noise}"
SEEDS="${SEEDS:-42 123}"
MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-p2-hard-c1-ablation}"
export PYTHONPATH=.
export MPLCONFIGDIR

mkdir -p "$GATE_DIR" "$OUTPUT_DIR" "$MPLCONFIGDIR"

if [[ "${P2_ALLOW_CPU:-0}" == "1" ]]; then
  echo "[ablation] gpu preflight: CPU override enabled via P2_ALLOW_CPU=1"
  "$PYTHON_BIN" P2/check_gpu_access.py \
    --json-out "$GATE_DIR/gpu_preflight_hard_c1_ablation.json" || true
else
  echo "[ablation] gpu preflight: requiring CUDA"
  if ! "$PYTHON_BIN" P2/check_gpu_access.py \
    --require-cuda \
    --json-out "$GATE_DIR/gpu_preflight_hard_c1_ablation.json"; then
    cat <<'EOF'
[ablation] CUDA is not visible in this execution namespace.
[ablation] Do not launch the full hard-C1 ablation matrix on CPU.
[ablation] Future agents should rerun the same command with escalated/GPU-visible execution:
[ablation]   bash P2/run_p2_hard_c1_ablation.sh
[ablation] For a deliberate CPU smoke only, use:
[ablation]   P2_ALLOW_CPU=1 EPOCHS=1 SEEDS="42" bash P2/run_p2_hard_c1_ablation.sh
EOF
    exit 1
  fi
fi

echo "[ablation] strict source preflight: hard C1"
PYTHONPATH=P1 "$PYTHON_BIN" -m detseg.preflight_data_gate \
  --data-dir "$HARD_SOURCE" \
  --mode strict \
  --json-out "$GATE_DIR/source_c1_preflight.json"

if [[ ! -f "$HARD_CACHE/feature_cache_audit.json" ]]; then
  echo "[ablation] build hard C1 cache"
  "$PYTHON_BIN" P2/build_feature_cache.py \
    --source "$HARD_SOURCE" \
    --output "$HARD_CACHE" \
    --config P2/configs/p2_v0_tcn_fcos_multimodal.yaml \
    --background-source "$BACKGROUND_SOURCE" \
    --background-fraction 0.20 \
    --visual-audit-samples 12 \
    --overwrite
fi

echo "[ablation] verify hard C1 cache"
"$PYTHON_BIN" P2/verify_feature_cache.py --root "$HARD_CACHE"
"$PYTHON_BIN" P2/audit_p2_class_features.py \
  --root "$HARD_CACHE" \
  --output-prefix class_feature_audit

echo "[ablation] unit tests"
"$PYTHON_BIN" -m pytest -q P2/tests

for seed in $SEEDS; do
  echo "[ablation] raw seed ${seed}"
  "$PYTHON_BIN" P2/train_p2_detection.py \
    --data-dir "$HARD_CACHE" \
    --output-dir "$OUTPUT_DIR" \
    --channels signal \
    --epochs "$EPOCHS" \
    --batch-size "$BATCH_SIZE" \
    --num-workers "$NUM_WORKERS" \
    --param-budget "$PARAM_BUDGET" \
    --seed "$seed" \
    --run-id "abl_c1_raw_s${seed}"

  echo "[ablation] full plain seed ${seed}"
  "$PYTHON_BIN" P2/train_p2_detection.py \
    --data-dir "$HARD_CACHE" \
    --output-dir "$OUTPUT_DIR" \
    --channels all \
    --epochs "$EPOCHS" \
    --batch-size "$BATCH_SIZE" \
    --num-workers "$NUM_WORKERS" \
    --param-budget "$PARAM_BUDGET" \
    --seed "$seed" \
    --run-id "abl_c1_full_plain_s${seed}"

  echo "[ablation] full event aux only seed ${seed}"
  "$PYTHON_BIN" P2/train_p2_detection.py \
    --data-dir "$HARD_CACHE" \
    --output-dir "$OUTPUT_DIR" \
    --channels all \
    --epochs "$EPOCHS" \
    --batch-size "$BATCH_SIZE" \
    --num-workers "$NUM_WORKERS" \
    --param-budget "$PARAM_BUDGET" \
    --event-aux-weight 0.5 \
    --event-aux-score-mode product \
    --seed "$seed" \
    --run-id "abl_c1_full_event_aux_s${seed}"

  echo "[ablation] full scale ordinal only seed ${seed}"
  "$PYTHON_BIN" P2/train_p2_detection.py \
    --data-dir "$HARD_CACHE" \
    --output-dir "$OUTPUT_DIR" \
    --channels all \
    --epochs "$EPOCHS" \
    --batch-size "$BATCH_SIZE" \
    --num-workers "$NUM_WORKERS" \
    --param-budget "$PARAM_BUDGET" \
    --lambda-scale-ord 0.10 \
    --scale-ord-margin 0.50 \
    --scale-ord-class-weights 1,1,2 \
    --seed "$seed" \
    --run-id "abl_c1_full_scale_ord_s${seed}"

  echo "[ablation] full class balanced seed ${seed}"
  "$PYTHON_BIN" P2/train_p2_detection.py \
    --data-dir "$HARD_CACHE" \
    --output-dir "$OUTPUT_DIR" \
    --channels all \
    --epochs "$EPOCHS" \
    --batch-size "$BATCH_SIZE" \
    --num-workers "$NUM_WORKERS" \
    --param-budget "$PARAM_BUDGET" \
    --class-weights auto \
    --seed "$seed" \
    --run-id "abl_c1_full_class_balanced_s${seed}"
done

echo "[ablation] aggregate"
"$PYTHON_BIN" P2/aggregate_p2_runs.py --output-dir "$OUTPUT_DIR"

echo "[ablation] calibrate thresholds"
"$PYTHON_BIN" P2/calibrate_p2_thresholds.py \
  --output-dir "$OUTPUT_DIR" \
  --thresholds 0.30,0.32,0.34,0.36,0.38,0.40,0.42,0.44,0.46,0.48,0.50,0.52,0.54,0.56,0.58,0.60 \
  --max-background-fpr 0.05 \
  --batch-size "$BATCH_SIZE" \
  --output-suffix _fpr005

echo "[ablation] diagnose runs"
for run_json in "$OUTPUT_DIR"/runs/*.json; do
  "$PYTHON_BIN" P2/diagnose_p2_run.py \
    --output-dir "$OUTPUT_DIR" \
    --run-json "$run_json" \
    --split test \
    --threshold-source calibrated \
    --calibrated-thresholds "$OUTPUT_DIR/calibrated_thresholds_fpr005.json" \
    --batch-size "$BATCH_SIZE"
done

echo "[ablation] inspect long-event handling"
"$PYTHON_BIN" P2/inspect_p2_long_event_handling.py \
  --root "$HARD_CACHE" \
  --output-dir "$OUTPUT_DIR/long_event_inspection"

echo "[ablation] summarize component effects"
"$PYTHON_BIN" P2/summarize_p2_hard_c1_ablation.py \
  --output-dir "$OUTPUT_DIR" \
  --calibration-suffix _fpr005

echo "[ablation] complete: $OUTPUT_DIR"
