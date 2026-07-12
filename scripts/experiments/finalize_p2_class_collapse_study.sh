#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
WORKSPACE_DIR="$(cd "${PROJECT_DIR}/.." && pwd)"
cd "${WORKSPACE_DIR}"

PYTHON_BIN="${PYTHON_BIN:-.venv/bin/python}"
AUDIT_DIR="${AUDIT_DIR:-artifacts/segmentation-at-any-hardware-cost/p2_final_class_collapse_audit_20260712}"
FACTORIAL_DIR="${FACTORIAL_DIR:-artifacts/segmentation-at-any-hardware-cost/p2_final_objective_factorial_e10}"
GATE_A_DIR="${GATE_A_DIR:-artifacts/segmentation-at-any-hardware-cost/p2_gate_a_corrected_external_background_20260712}"
SOURCE_ROOT="${SOURCE_ROOT:-datasets/processed/particles2snr-f-dual-clean-c1-yolo-4class/v1}"
NOISE_ROOT="${NOISE_ROOT:-datasets/processed/noise/v1}"
PAPER_SUMMARY="${PAPER_SUMMARY:-${FACTORIAL_DIR}/final_analysis/corrected_paper_comparison_summary.json}"
PRODUCT_CALIBRATION="${PRODUCT_CALIBRATION:-${AUDIT_DIR}/calibration/per_class_product_fpr010.json}"
RAW_CALIBRATION="${RAW_CALIBRATION:-${AUDIT_DIR}/calibration/per_class_raw_event_aux_fpr010.json}"
RAW_STRESS_CALIBRATION="${RAW_STRESS_CALIBRATION:-${AUDIT_DIR}/calibration/per_class_raw_event_aux_stress_fpr010.json}"

"${PYTHON_BIN}" segmentation-at-any-hardware-cost/scripts/summarization/finalize_p2_class_collapse_audit.py \
  --audit-dir "${AUDIT_DIR}" \
  --diagnostics-dir "${FACTORIAL_DIR}/diagnostics" \
  --source-root "${SOURCE_ROOT}" \
  --noise-root "${NOISE_ROOT}"

"${PYTHON_BIN}" segmentation-at-any-hardware-cost/scripts/summarization/finalize_p2_writing_freeze.py \
  --audit-dir "${AUDIT_DIR}/class_collapse" \
  --product-calibration "${PRODUCT_CALIBRATION}" \
  --raw-calibration "${RAW_CALIBRATION}" \
  --raw-stress-calibration "${RAW_STRESS_CALIBRATION}" \
  --output-dir "${AUDIT_DIR}/final_analysis"

"${PYTHON_BIN}" segmentation-at-any-hardware-cost/scripts/summarization/build_p2_paper_handoff.py \
  --audit-dir "${AUDIT_DIR}" \
  --factorial-dir "${FACTORIAL_DIR}" \
  --gate-a-dir "${GATE_A_DIR}" \
  --paper-summary "${PAPER_SUMMARY}" \
  --writing-freeze "${AUDIT_DIR}/final_analysis/writing_freeze_analysis.json"

mkdir -p "${AUDIT_DIR}/provenance"
git rev-parse HEAD > "${AUDIT_DIR}/provenance/workspace_git_revision.txt"
git status --short > "${AUDIT_DIR}/provenance/workspace_git_status.txt"
git diff > "${AUDIT_DIR}/provenance/workspace_changes.patch"
git -C segmentation-at-any-hardware-cost rev-parse HEAD > "${AUDIT_DIR}/provenance/p2_git_revision.txt"
git -C segmentation-at-any-hardware-cost status --short > "${AUDIT_DIR}/provenance/p2_git_status.txt"
git -C segmentation-at-any-hardware-cost diff --binary > "${AUDIT_DIR}/provenance/p2_changes.patch"
git -C segmentation-at-any-hardware-cost ls-files --cached --others --exclude-standard \
  | sort > "${AUDIT_DIR}/provenance/p2_source_files.txt"
SOURCE_LIST="$(realpath "${AUDIT_DIR}/provenance/p2_source_files.txt")"
SOURCE_ARCHIVE="$(realpath -m "${AUDIT_DIR}/provenance/p2_source_snapshot.tar.gz")"
tar -czf "${SOURCE_ARCHIVE}" \
  -C segmentation-at-any-hardware-cost \
  -T "${SOURCE_LIST}"

{
  sha256sum "${FACTORIAL_DIR}/artifact_inventory.sha256"
  sha256sum "${GATE_A_DIR}/artifact_inventory.sha256"
  sha256sum "${FACTORIAL_DIR}"/*_best.pth
} > "${AUDIT_DIR}/input_references.sha256"

"${PYTHON_BIN}" - "${AUDIT_DIR}" "${FACTORIAL_DIR}" "${GATE_A_DIR}" <<'PY'
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

audit, factorial, gate_a = map(Path, sys.argv[1:])
selection = json.loads((gate_a / "corrected_selection/final_objective_selection.json").read_text())
workspace_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
p2_commit = subprocess.check_output(["git", "-C", "segmentation-at-any-hardware-cost", "rev-parse", "HEAD"], text=True).strip()
workspace_dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())
p2_dirty = bool(subprocess.check_output(["git", "-C", "segmentation-at-any-hardware-cost", "status", "--porcelain"], text=True).strip())
run = {
    "schema_version": 1,
    "project": "segmentation-at-any-hardware-cost",
    "run_id": audit.name,
    "kind": "p2_writing_freeze",
    "status": "complete",
    "created_at": datetime.now(timezone.utc).isoformat(),
    "dataset": "particles2snr-f-dual-clean-c1-yolo-4class@v1",
    "repositories": {
        "workspace": {"commit": workspace_commit, "dirty": workspace_dirty},
        "segmentation-at-any-hardware-cost": {"commit": p2_commit, "dirty": p2_dirty},
    },
    "command": "segmentation-at-any-hardware-cost/scripts/experiments/finalize_p2_class_collapse_study.sh",
    "frozen_factorial_bundle": str(factorial),
    "corrected_gate_a_bundle": str(gate_a),
    "training_performed": False,
    "candidate_selection_reopened": False,
    "disposition": "reject_no_eligible_candidate_at_gate2",
    "selection_status": selection["status"],
    "selected_variant": None,
    "bounded_descriptive_pair": [selection.get("selected_variant"), selection.get("comparator_variant")],
    "recovery_experiment": "validation_selected_per_class_product_and_raw_score",
    "recovery_result": "no_seed_matrix_rescued",
    "final_stop": True,
}
(audit / "run.json").write_text(json.dumps(run, indent=2) + "\n")

failed = """# P2 Final Audit Failed Attempts

## Original external-background evaluation

The original stress report recorded a 305-row manifest but silently omitted all external rows. Gate A repaired path resolution, added fail-closed tests, and reevaluated all twelve frozen checkpoints. The original bundle remains unchanged and its stress claims are superseded.

## Class-collapse job 23479688

The first decomposition job was cancelled during its first checkpoint after review found that no-overlap and background rows lacked the prediction intervals required for representative panels. Its partial output was preserved remotely with suffix `_failed_missing_panel_fields_job23479688`. No evidence from that attempt is used. Job 23479689 restarted from an empty versioned directory with the corrected schema.

## First local recovery launch

The first local per-class recovery launch stopped before inference because normalized run manifests referenced the canonical interim cache, which had not been materialized locally after workspace migration. The exact 3.9 GB immutable cache was synchronized from the legacy remote tree, its three metadata hashes matched the producing cache, and all 5,247 cache files passed provenance verification before relaunch.

## Per-class and raw-score recovery

Validation-selected per-class product thresholds failed to rescue any of the twelve checkpoints. Raw class scoring also failed to rescue any of the six event-objective checkpoints. These negative diagnostics close the threshold-only explanation and are retained as final evidence rather than discarded.

## Raw-score external FPR correction

Critical review found that external raw-score FPR was initially derived from product-decoded candidate rows, which could theoretically omit a high raw-score candidate suppressed below the 0.01 product floor. All six event-objective checkpoints were therefore rerun in raw-score mode directly on the 425 standard plus 305 external backgrounds. The corrected direct counts matched the preliminary totals and did not change the conclusion.
"""
(audit / "FAILED_ATTEMPTS.md").write_text(failed)

reproduce = f"""# Reproduce P2 Writing-Freeze Analysis

Run from the workspace root. These commands perform frozen-checkpoint inference and CPU analysis only; they perform no training or selection.

```bash
REGEN_DIR=artifacts/segmentation-at-any-hardware-cost/p2_writing_freeze_regenerated
test ! -e "${{REGEN_DIR}}"

.venv/bin/python segmentation-at-any-hardware-cost/scripts/data/verify_feature_cache.py \\
  --root datasets/interim/segmentation-at-any-hardware-cost/p2_c1_multimodal_dual_clean_jupyter_gain_composition_strong_v1

OUTPUT_DIR="${{REGEN_DIR}}" \\
  bash segmentation-at-any-hardware-cost/scripts/experiments/run_p2_class_collapse_audit.sh

.venv/bin/python segmentation-at-any-hardware-cost/scripts/calibration/calibrate_p2_per_class_thresholds.py \\
  --output-dir "${{REGEN_DIR}}/calibration" --runs-dir {factorial}/runs \\
  --checkpoint-dir {factorial} --thresholds 0.01,0.05,0.10,0.20,0.30,0.40,0.50,0.60,0.70,0.80,0.90 \\
  --max-background-fpr 0.10 --output-prefix per_class_product_fpr010

.venv/bin/python segmentation-at-any-hardware-cost/scripts/calibration/calibrate_p2_per_class_thresholds.py \\
  --output-dir "${{REGEN_DIR}}/calibration" --runs-dir {factorial}/runs \\
  --checkpoint-dir {factorial} --run-tag-regex '(final_obj_event_only|abl_c1_raw)' \\
  --thresholds 0.01,0.05,0.10,0.20,0.30,0.40,0.50,0.60,0.70,0.80,0.90 \\
  --max-background-fpr 0.10 --event-aux-score-mode-override none \\
  --output-prefix per_class_raw_event_aux_fpr010

.venv/bin/python segmentation-at-any-hardware-cost/scripts/calibration/calibrate_p2_per_class_thresholds.py \\
  --output-dir "${{REGEN_DIR}}/calibration" --runs-dir {factorial}/runs \\
  --checkpoint-dir {factorial} --run-tag-regex '(final_obj_event_only|abl_c1_raw)' \\
  --thresholds 0.01,0.05,0.10,0.20,0.30,0.40,0.50,0.60,0.70,0.80,0.90 \\
  --max-background-fpr 0.10 --event-aux-score-mode-override none \\
  --background-manifest artifacts/cross-project/reports/background_stress_pool_audit_20260709/background_stress_candidates.csv \\
  --repo-root . --output-prefix per_class_raw_event_aux_stress_fpr010

AUDIT_DIR="${{REGEN_DIR}}" \\
  bash segmentation-at-any-hardware-cost/scripts/experiments/finalize_p2_class_collapse_study.sh

.venv/bin/python segmentation-at-any-hardware-cost/scripts/audit/audit_p2_class_collapse_evidence.py \\
  --bundle "${{REGEN_DIR}}"
```

The frozen bundle remains immutable. Compare canonical machine-readable outputs after regeneration; timestamps, absolute output paths, provenance status, and the self-referential inventory are intentionally excluded from byte-for-byte comparison. Inputs are referenced by `input_references.sha256`; frozen checkpoints are not copied into this bundle.
"""
(audit / "REPRODUCE_ANALYSIS.md").write_text(reproduce)

index = """# P2 Final Paper Evidence Index

- `ROOT_CAUSE_DECISION.md`: corrected conclusion and stop decision.
- `class_collapse/CLASS_COLLAPSE_ROOT_CAUSE.md`: quantified zero-AP mechanisms.
- `BACKGROUND_FAILURE_ANALYSIS.md`: corrected standard/external FPR evidence.
- `REPRESENTATIVE_FAILURES.md`: deterministic panel policy and counts.
- `paper/tables/`: ten manuscript tables.
- `paper/figures/`: manuscript figures.
- `paper/manuscript/`: Methods, Results, Discussion, and Limitations drafts.
- `FINAL_EVIDENCE_AUDIT.md`: completion and consistency audit.
- `final_analysis/WRITING_FREEZE_DECISION.md`: definitive recovery result and stop decision.
- `final_analysis/operating_policy_by_run.csv`: metric-equivalent recovery evidence.
- `provenance/p2_source_snapshot.tar.gz`: reconstructable tracked and untracked P2 source.
- `REPRODUCE_ANALYSIS.md`: exact no-training reproduction commands.
- `input_references.sha256`: frozen input references and checkpoint hashes.
- `artifact_inventory.sha256`: complete output checksums.
"""
(audit / "PAPER_EVIDENCE_INDEX.md").write_text(index)
PY

"${PYTHON_BIN}" segmentation-at-any-hardware-cost/scripts/audit/audit_p2_class_collapse_evidence.py \
  --bundle "${AUDIT_DIR}"

find "${AUDIT_DIR}" -type f ! -name artifact_inventory.sha256 -print0 \
  | sort -z | xargs -0 sha256sum > "${AUDIT_DIR}/artifact_inventory.sha256"
sha256sum -c "${AUDIT_DIR}/artifact_inventory.sha256"

.venv/bin/workspace artifacts validate "${AUDIT_DIR}"

echo "[p2-final-class-collapse] complete: ${AUDIT_DIR}"
