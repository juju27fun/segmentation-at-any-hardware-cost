#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
WORKSPACE_DIR="$(cd "${PROJECT_DIR}/.." && pwd)"
cd "${WORKSPACE_DIR}"

PYTHON_BIN="${PYTHON_BIN:-.venv/bin/python}"
WORKSPACE_BIN="${WORKSPACE_BIN:-.venv/bin/workspace}"
FINAL_DIR="${FINAL_DIR:-artifacts/segmentation-at-any-hardware-cost/p2_final_confirmation_e10}"
FACTORIAL_DIR="${FACTORIAL_DIR:-artifacts/segmentation-at-any-hardware-cost/p2_final_objective_factorial_e10}"
HARD_CACHE="${HARD_CACHE:-datasets/interim/segmentation-at-any-hardware-cost/p2_c1_multimodal_dual_clean_jupyter_gain_composition_strong_v1}"
PAPER_SUMMARY="${PAPER_SUMMARY:-artifacts/cross-project/reports/p1_p2_p3_paper_comparison_20260710_corrected_dual_clean/paper_comparison_summary.json}"
PROVENANCE_AUDIT="${PROVENANCE_AUDIT:-artifacts/cross-project/remote-pfcalcul/20260710_p2_dual_clean_channel_confirm_e10_a30/cache_provenance/feature_cache_audit.json}"
ANALYSIS_DIR="${FINAL_DIR}/final_analysis"
LATENCY_DIR="${ANALYSIS_DIR}/selected_latency_a30"
SOURCE_DIR="${ANALYSIS_DIR}/code_snapshot"

test -f "${FINAL_DIR}/run.json"
test -f "${FINAL_DIR}/final_objective_selection.json"
test -f "${FACTORIAL_DIR}/final_objective_selection.json"
test -f "${PAPER_SUMMARY}"
test -f "${PROVENANCE_AUDIT}"
mkdir -p "${ANALYSIS_DIR}/objective_factorial" "${LATENCY_DIR}" "${SOURCE_DIR}"

selected="$(${PYTHON_BIN} -c 'import json,sys; print(json.load(open(sys.argv[1], encoding="utf-8"))["selected_variant"])' "${FINAL_DIR}/final_objective_selection.json")"
case "${selected}" in
  scale_event)
    selected_regex='(abl_c1_raw_s[0-9]+|final_obj_scale_event_s[0-9]+)$'
    ;;
  plain|scale_only|event_only)
    selected_regex="final_obj_${selected}_s[0-9]+$"
    ;;
  *)
    echo "[p2-final-freeze] unknown selected variant: ${selected}" >&2
    exit 2
    ;;
esac

echo "[p2-final-freeze] exact selected latency: ${selected}"
"${PYTHON_BIN}" tools/benchmarks/benchmark_p1_p2_p3_end_to_end_latency.py \
  --output-dir "${LATENCY_DIR}" \
  --p2-runs-dir "${FINAL_DIR}/runs" \
  --p2-run-tag-regex "${selected_regex}" \
  --p2-dataset-root "${HARD_CACHE}" \
  --p2-checkpoint-dir "${FINAL_DIR}" \
  --require-checkpoint \
  --modes online \
  --split test \
  --max-samples 25 \
  --warmup 3 \
  --repeats 2 \
  --device cuda \
  --torch-threads 4 \
  --min-score 0.05 \
  --nms-iou 0.50 \
  --topk-per-level 200 \
  --max-per-signal 100 \
  --optimize-p2-online-features

cp "${FACTORIAL_DIR}/final_objective_selection.json" "${ANALYSIS_DIR}/objective_factorial/"
cp "${FACTORIAL_DIR}/FINAL_OBJECTIVE_SELECTION.md" "${ANALYSIS_DIR}/objective_factorial/"
cp "${FACTORIAL_DIR}/final_protocol_audit.json" "${ANALYSIS_DIR}/objective_factorial/"
cp "${FINAL_DIR}/final_diagnostics_summary.json" "${ANALYSIS_DIR}/"
cp "${FINAL_DIR}/FINAL_DIAGNOSTICS.md" "${ANALYSIS_DIR}/"

echo "[p2-final-freeze] exact source snapshot"
tar \
  --exclude='__pycache__' \
  --exclude='.pytest_cache' \
  -czf "${SOURCE_DIR}/p2_source.tar.gz" \
  segmentation-at-any-hardware-cost/p2 \
  segmentation-at-any-hardware-cost/scripts \
  segmentation-at-any-hardware-cost/configs \
  segmentation-at-any-hardware-cost/pyproject.toml
tar \
  --exclude='__pycache__' \
  -czf "${SOURCE_DIR}/detseg_source.tar.gz" \
  SMI_Detection_CNN_transformers/detseg
cp tools/benchmarks/benchmark_p1_p2_p3_end_to_end_latency.py "${SOURCE_DIR}/"
git -c safe.directory='*' rev-parse HEAD > "${SOURCE_DIR}/workspace_git_revision.txt"
git -c safe.directory='*' status --short > "${SOURCE_DIR}/workspace_git_status.txt"
git -c safe.directory='*' diff --binary -- tools/benchmarks/benchmark_p1_p2_p3_end_to_end_latency.py \
  > "${SOURCE_DIR}/workspace_latency_benchmark.patch"
git -c safe.directory='*' -C segmentation-at-any-hardware-cost rev-parse HEAD \
  > "${SOURCE_DIR}/p2_git_revision.txt"
git -c safe.directory='*' -C segmentation-at-any-hardware-cost status --short \
  > "${SOURCE_DIR}/p2_git_status.txt"
git -c safe.directory='*' -C segmentation-at-any-hardware-cost diff --binary \
  > "${SOURCE_DIR}/p2_tracked_changes.patch"
find "${SOURCE_DIR}" -type f ! -name source_inventory.sha256 -print0 \
  | sort -z \
  | xargs -0 sha256sum > "${SOURCE_DIR}/source_inventory.sha256"

"${PYTHON_BIN}" segmentation-at-any-hardware-cost/scripts/summarization/finalize_p2_study.py \
  --final-dir "${FINAL_DIR}" \
  --factorial-dir "${FACTORIAL_DIR}" \
  --corrected-paper-summary "${PAPER_SUMMARY}" \
  --provenance-audit "${PROVENANCE_AUDIT}" \
  --selected-latency-samples "${LATENCY_DIR}/latency_samples.csv"

inventory="${FINAL_DIR}/artifact_inventory.sha256"
find "${FINAL_DIR}" -type f ! -name "$(basename "${inventory}")" -print0 \
  | sort -z \
  | xargs -0 sha256sum > "${inventory}"

"${PYTHON_BIN}" segmentation-at-any-hardware-cost/scripts/audit/audit_p2_final_evidence.py \
  --final-dir "${FINAL_DIR}" \
  --factorial-dir "${FACTORIAL_DIR}" \
  --provenance-audit "${PROVENANCE_AUDIT}"

find "${FINAL_DIR}" -type f ! -name "$(basename "${inventory}")" -print0 \
  | sort -z \
  | xargs -0 sha256sum > "${inventory}"
"${WORKSPACE_BIN}" artifacts validate "${FINAL_DIR}"
echo "[p2-final-freeze] complete: ${FINAL_DIR}"
