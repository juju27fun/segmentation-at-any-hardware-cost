#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-P0/venv/bin/python}"
EPOCHS="${EPOCHS:-10}"
BATCH_SIZE="${BATCH_SIZE:-16}"
NUM_WORKERS="${NUM_WORKERS:-0}"
PARAM_BUDGET="${PARAM_BUDGET:-500000}"
OUTPUT_DIR="${OUTPUT_DIR:-P2/results/p2_evidence_gate_dual_clean_candidate}"
GATE_DIR="${GATE_DIR:-P2/results/gate_dual_clean_candidate_evidence}"
SANITY_CACHE="${SANITY_CACHE:-P2/data/p2_v3_multimodal_sanity_dual_clean_candidate_v0}"
HARD_CACHE="${HARD_CACHE:-P2/data/p2_c1_multimodal_dual_clean_candidate_v0}"
SANITY_SOURCE="${SANITY_SOURCE:-P1/data/yolo/canonical/yolo_dataset_v3}"
HARD_SOURCE="${HARD_SOURCE:-P0/data/processed/dataset_Particles2SNR_F_dual_clean_candidate_c1_yolo_trainval}"
BACKGROUND_SOURCE="${BACKGROUND_SOURCE:-P0/data/processed/Noise}"
HARD_AUGMENTATION_CONFIG="${HARD_AUGMENTATION_CONFIG:-}"
HARD_AUGMENTATION_VARIANTS_PER_SAMPLE="${HARD_AUGMENTATION_VARIANTS_PER_SAMPLE:-0}"
HARD_AUGMENTATION_SEED="${HARD_AUGMENTATION_SEED:-42}"
MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-p2-gate}"
export PYTHONPATH=.
export MPLCONFIGDIR

mkdir -p "$GATE_DIR" "$OUTPUT_DIR" "$MPLCONFIGDIR"

if [[ "${P2_ALLOW_CPU:-0}" == "1" ]]; then
  echo "[gate] gpu preflight: CPU override enabled via P2_ALLOW_CPU=1"
  "$PYTHON_BIN" P2/check_gpu_access.py \
    --json-out "$GATE_DIR/gpu_preflight.json" || true
else
  echo "[gate] gpu preflight: requiring CUDA"
  if ! "$PYTHON_BIN" P2/check_gpu_access.py \
    --require-cuda \
    --json-out "$GATE_DIR/gpu_preflight.json"; then
    cat <<'EOF'
[gate] CUDA is not visible in this execution namespace.
[gate] Do not launch the full P2 evidence gate on CPU.
[gate] Future agents should rerun the same command with escalated/GPU-visible execution:
[gate]   bash P2/run_p2_evidence_gate.sh
[gate] For a deliberate CPU smoke only, use:
[gate]   P2_ALLOW_CPU=1 EPOCHS=1 bash P2/run_p2_evidence_gate.sh
EOF
    exit 1
  fi
fi

echo "[gate] strict source preflight: sanity"
PYTHONPATH=P1 "$PYTHON_BIN" -m detseg.preflight_data_gate \
  --data-dir "$SANITY_SOURCE" \
  --mode strict \
  --json-out "$GATE_DIR/source_v3_preflight.json"

echo "[gate] strict source preflight: hard C1"
PYTHONPATH=P1 "$PYTHON_BIN" -m detseg.preflight_data_gate \
  --data-dir "$HARD_SOURCE" \
  --mode strict \
  --json-out "$GATE_DIR/source_c1_preflight.json"

echo "[gate] build sanity cache"
"$PYTHON_BIN" P2/build_feature_cache.py \
  --source "$SANITY_SOURCE" \
  --output "$SANITY_CACHE" \
  --config P2/configs/p2_v0_tcn_fcos_multimodal.yaml \
  --background-source "$BACKGROUND_SOURCE" \
  --background-fraction 0.20 \
  --visual-audit-samples 12 \
  --overwrite

echo "[gate] build hard C1 cache"
hard_cache_args=(
  P2/build_feature_cache.py
  --source "$HARD_SOURCE" \
  --output "$HARD_CACHE" \
  --config P2/configs/p2_v0_tcn_fcos_multimodal.yaml \
  --background-source "$BACKGROUND_SOURCE" \
  --background-fraction 0.20 \
  --visual-audit-samples 12 \
  --overwrite
)
if [[ -n "$HARD_AUGMENTATION_CONFIG" ]]; then
  echo "[gate] hard C1 augmentation: $HARD_AUGMENTATION_CONFIG (${HARD_AUGMENTATION_VARIANTS_PER_SAMPLE} variant/sample)"
  hard_cache_args+=(
    --augmentation-config "$HARD_AUGMENTATION_CONFIG"
    --augmentation-variants-per-sample "$HARD_AUGMENTATION_VARIANTS_PER_SAMPLE"
    --augmentation-seed "$HARD_AUGMENTATION_SEED"
  )
fi
"$PYTHON_BIN" "${hard_cache_args[@]}"

echo "[gate] verify caches"
"$PYTHON_BIN" P2/verify_feature_cache.py --root "$SANITY_CACHE"
"$PYTHON_BIN" P2/verify_feature_cache.py --root "$HARD_CACHE"
"$PYTHON_BIN" P2/audit_p2_class_features.py \
  --root "$HARD_CACHE" \
  --output-prefix class_feature_audit

echo "[gate] unit tests"
"$PYTHON_BIN" -m pytest -q P2/tests

echo "[gate] train sanity raw-only"
"$PYTHON_BIN" P2/train_p2_detection.py \
  --data-dir "$SANITY_CACHE" \
  --output-dir "$OUTPUT_DIR" \
  --channels signal \
  --epochs "$EPOCHS" \
  --batch-size "$BATCH_SIZE" \
  --num-workers "$NUM_WORKERS" \
  --param-budget "$PARAM_BUDGET" \
  --seed 42 \
  --run-id gate_sanity_raw_s42

echo "[gate] train sanity full multimodal"
"$PYTHON_BIN" P2/train_p2_detection.py \
  --data-dir "$SANITY_CACHE" \
  --output-dir "$OUTPUT_DIR" \
  --channels all \
  --epochs "$EPOCHS" \
  --batch-size "$BATCH_SIZE" \
  --num-workers "$NUM_WORKERS" \
  --param-budget "$PARAM_BUDGET" \
  --seed 42 \
  --run-id gate_sanity_full_s42

echo "[gate] train hard C1 raw-only"
"$PYTHON_BIN" P2/train_p2_detection.py \
  --data-dir "$HARD_CACHE" \
  --output-dir "$OUTPUT_DIR" \
  --channels signal \
  --epochs "$EPOCHS" \
  --batch-size "$BATCH_SIZE" \
  --num-workers "$NUM_WORKERS" \
  --param-budget "$PARAM_BUDGET" \
  --seed 42 \
  --run-id gate_c1_raw_s42

for seed in 42 123; do
  echo "[gate] train hard C1 full multimodal candidate seed ${seed}"
  "$PYTHON_BIN" P2/train_p2_detection.py \
    --data-dir "$HARD_CACHE" \
    --output-dir "$OUTPUT_DIR" \
    --channels all \
    --epochs "$EPOCHS" \
    --batch-size "$BATCH_SIZE" \
    --num-workers "$NUM_WORKERS" \
    --background-sample-weight 2 \
    --param-budget "$PARAM_BUDGET" \
    --lambda-scale-ord 0.10 \
    --scale-ord-margin 0.50 \
    --scale-ord-class-weights 1,1,2 \
    --event-aux-weight 0.5 \
    --event-aux-score-mode product \
    --seed "$seed" \
    --run-id "gate_c1_full_candidate_s${seed}"
done

echo "[gate] aggregate"
"$PYTHON_BIN" P2/aggregate_p2_runs.py --output-dir "$OUTPUT_DIR"

echo "[gate] calibrate thresholds"
"$PYTHON_BIN" P2/calibrate_p2_thresholds.py \
  --output-dir "$OUTPUT_DIR" \
  --thresholds 0.30,0.32,0.34,0.36,0.38,0.40,0.42,0.44,0.46,0.48,0.50,0.52,0.54,0.56,0.58,0.60 \
  --max-background-fpr 0.05 \
  --batch-size "$BATCH_SIZE" \
  --output-suffix _fpr005

echo "[gate] diagnose runs"
for run_json in "$OUTPUT_DIR"/runs/*.json; do
  "$PYTHON_BIN" P2/diagnose_p2_run.py \
    --output-dir "$OUTPUT_DIR" \
    --run-json "$run_json" \
    --split test \
    --threshold-source calibrated \
    --calibrated-thresholds "$OUTPUT_DIR/calibrated_thresholds_fpr005.json" \
    --batch-size "$BATCH_SIZE"
done

echo "[gate] summarize decision"
"$PYTHON_BIN" P2/summarize_p2_evidence_gate.py \
  --output-dir "$OUTPUT_DIR" \
  --gate-dir "$GATE_DIR" \
  --sanity-cache "$SANITY_CACHE" \
  --hard-cache "$HARD_CACHE" \
  --hard-augmentation-config "$HARD_AUGMENTATION_CONFIG" \
  --calibration-suffix _fpr005

echo "[gate] complete: $OUTPUT_DIR"
