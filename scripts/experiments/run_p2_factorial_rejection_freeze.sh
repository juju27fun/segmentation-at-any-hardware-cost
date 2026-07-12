#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
WORKSPACE_DIR="$(cd "${PROJECT_DIR}/.." && pwd)"
cd "${WORKSPACE_DIR}"

PYTHON_BIN="${PYTHON_BIN:-.venv/bin/python}"
WORKSPACE_BIN="${WORKSPACE_BIN:-.venv/bin/workspace}"
FACTORIAL_DIR="${FACTORIAL_DIR:-artifacts/segmentation-at-any-hardware-cost/p2_final_objective_factorial_e10}"
PAPER_SUMMARY="${PAPER_SUMMARY:-artifacts/cross-project/reports/p1_p2_p3_paper_comparison_20260710_corrected_dual_clean/paper_comparison_summary.json}"
PROVENANCE_AUDIT="${PROVENANCE_AUDIT:-artifacts/cross-project/remote-pfcalcul/20260710_p2_dual_clean_channel_confirm_e10_a30/cache_provenance/feature_cache_audit.json}"
ANALYSIS_DIR="${FACTORIAL_DIR}/final_analysis"
SOURCE_DIR="${ANALYSIS_DIR}/code_snapshot"

test -f "${FACTORIAL_DIR}/final_objective_selection.json"
test -f "${FACTORIAL_DIR}/final_diagnostics_summary.json"
test -f "${PAPER_SUMMARY}"
test -f "${PROVENANCE_AUDIT}"
mkdir -p "${SOURCE_DIR}"
cp "${FACTORIAL_DIR}/final_diagnostics_summary.json" "${ANALYSIS_DIR}/"
cp "${FACTORIAL_DIR}/FINAL_DIAGNOSTICS.md" "${ANALYSIS_DIR}/"

tar --exclude='__pycache__' --exclude='.pytest_cache' -czf "${SOURCE_DIR}/p2_source.tar.gz" \
  segmentation-at-any-hardware-cost/p2 segmentation-at-any-hardware-cost/scripts \
  segmentation-at-any-hardware-cost/configs segmentation-at-any-hardware-cost/pyproject.toml
tar --exclude='__pycache__' -czf "${SOURCE_DIR}/detseg_source.tar.gz" SMI_Detection_CNN_transformers/detseg
cp tools/benchmarks/benchmark_p1_p2_p3_end_to_end_latency.py "${SOURCE_DIR}/"
git -c safe.directory='*' rev-parse HEAD > "${SOURCE_DIR}/workspace_git_revision.txt"
git -c safe.directory='*' status --short > "${SOURCE_DIR}/workspace_git_status.txt"
git -c safe.directory='*' diff --binary -- tools/benchmarks/benchmark_p1_p2_p3_end_to_end_latency.py \
  > "${SOURCE_DIR}/workspace_latency_benchmark.patch"
git -c safe.directory='*' -C segmentation-at-any-hardware-cost rev-parse HEAD > "${SOURCE_DIR}/p2_git_revision.txt"
git -c safe.directory='*' -C segmentation-at-any-hardware-cost status --short > "${SOURCE_DIR}/p2_git_status.txt"
git -c safe.directory='*' -C segmentation-at-any-hardware-cost diff --binary > "${SOURCE_DIR}/p2_tracked_changes.patch"
find "${SOURCE_DIR}" -type f ! -name source_inventory.sha256 -print0 | sort -z | xargs -0 sha256sum \
  > "${SOURCE_DIR}/source_inventory.sha256"

"${PYTHON_BIN}" segmentation-at-any-hardware-cost/scripts/summarization/finalize_p2_factorial_rejection.py \
  --factorial-dir "${FACTORIAL_DIR}" \
  --paper-summary "${PAPER_SUMMARY}" \
  --provenance-audit "${PROVENANCE_AUDIT}"

inventory="${FACTORIAL_DIR}/artifact_inventory.sha256"
find "${FACTORIAL_DIR}" -type f ! -name "$(basename "${inventory}")" -print0 | sort -z | xargs -0 sha256sum \
  > "${inventory}"
"${PYTHON_BIN}" segmentation-at-any-hardware-cost/scripts/audit/audit_p2_final_evidence.py \
  --factorial-dir "${FACTORIAL_DIR}" \
  --provenance-audit "${PROVENANCE_AUDIT}" \
  --factorial-rejection
find "${FACTORIAL_DIR}" -type f ! -name "$(basename "${inventory}")" -print0 | sort -z | xargs -0 sha256sum \
  > "${inventory}"
"${WORKSPACE_BIN}" artifacts validate "${FACTORIAL_DIR}"
echo "[p2-factorial-rejection-freeze] complete: ${FACTORIAL_DIR}"
