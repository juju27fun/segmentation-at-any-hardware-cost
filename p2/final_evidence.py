"""Completion audit for the final P2 class-collapse supplementary bundle."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def audit_final_bundle(root: Path) -> dict[str, Any]:
    checks = []

    def check(name: str, passed: bool, detail: Any) -> None:
        checks.append({"name": name, "status": "pass" if passed else "fail", "detail": detail})

    required = [
        "run.json",
        "ROOT_CAUSE_DECISION.md",
        "REPRODUCE_ANALYSIS.md",
        "FAILED_ATTEMPTS.md",
        "class_collapse/collapse_event_rows.csv",
        "class_collapse/collapse_summary_by_run.csv",
        "class_collapse/collapse_summary_by_variant.csv",
        "class_collapse/class_score_quantiles.csv",
        "class_collapse/threshold_class_recall.csv",
        "class_collapse/background_score_quantiles.csv",
        "class_collapse/event_vs_class_detection.csv",
        "class_collapse/threshold_recovery_summary.csv",
        "class_collapse/CLASS_COLLAPSE_ROOT_CAUSE.md",
        "class_collapse/class_collapse_root_cause.json",
        "representative_examples_manifest.csv",
        "REPRESENTATIVE_FAILURES.md",
        "background_failures_by_run.csv",
        "background_failures_by_category.csv",
        "BACKGROUND_FAILURE_ANALYSIS.md",
        "paper/manuscript/METHODS.md",
        "paper/manuscript/RESULTS.md",
        "paper/manuscript/DISCUSSION.md",
        "paper/manuscript/LIMITATIONS.md",
        "final_analysis/writing_freeze_analysis.json",
        "final_analysis/WRITING_FREEZE_DECISION.md",
        "final_analysis/operating_policy_by_run.csv",
        "final_analysis/event_head_summary.csv",
        "calibration/per_class_raw_event_aux_stress_fpr010.json",
        "provenance/p2_source_files.txt",
        "provenance/p2_source_snapshot.tar.gz",
    ]
    missing = [name for name in required if not (root / name).is_file()]
    check("required_files", not missing, {"required": len(required), "missing": missing})
    if missing:
        return {"status": "fail", "checks": checks}

    event_rows = _rows(root / "class_collapse/collapse_event_rows.csv")
    background_rows = _rows(root / "class_collapse/background_event_rows.csv")
    run_rows = _rows(root / "class_collapse/collapse_summary_by_run.csv")
    root_cause = json.loads((root / "class_collapse/class_collapse_root_cause.json").read_text())
    check("event_rows", len(event_rows) == 4596, len(event_rows))
    check("background_rows", len(background_rows) == 8760, len(background_rows))
    check("run_matrix", len(run_rows) == 12 and len({row["run_tag"] for row in run_rows}) == 12, len(run_rows))
    categories = {
        "matched_correct_class_iou050",
        "matched_wrong_class_iou050",
        "localized_iou010_to_050",
        "below_threshold_correct_candidate",
        "below_threshold_wrong_class_candidate",
        "no_overlap_prediction",
        "no_prediction",
    }
    unknown = sorted({row["error_category"] for row in event_rows} - categories)
    check("exclusive_categories", not unknown, unknown)
    count_fields = {f"class_{cid}_prediction_count_low_score" for cid in range(3)}
    check("per_class_candidate_counts", bool(event_rows) and count_fields <= set(event_rows[0]), sorted(count_fields))
    check("root_cause_gate", root_cause.get("status") == "pass" and bool(root_cause.get("zero_ap_cells")), {"status": root_cause.get("status"), "zero_ap_cells": len(root_cause.get("zero_ap_cells") or [])})

    representatives = _rows(root / "representative_examples_manifest.csv")
    panels = sorted((root / "representative_examples").glob("*.png"))
    check("representative_panels", len(representatives) == len(panels) and len(panels) > 0, {"manifest": len(representatives), "panels": len(panels)})
    deterministic = all(row.get("selection_key") and row.get("panel_file") for row in representatives)
    check("representative_selection_manifest", deterministic, len(representatives))

    background_by_run = _rows(root / "background_failures_by_run.csv")
    background_ok = len(background_by_run) == 12 and all(int(row["background_samples"]) == 730 for row in background_by_run)
    wilson_ok = background_ok and all(float(row["wilson95_high"]) <= 0.10 for row in background_by_run)
    check("corrected_background_denominators", background_ok, len(background_by_run))
    check("corrected_wilson_gate", wilson_ok, max((float(row["wilson95_high"]) for row in background_by_run), default=None))

    tables = sorted((root / "paper/tables").glob("*.csv"))
    figures = sorted((root / "paper/figures").glob("*.png"))
    manuscript = sorted((root / "paper/manuscript").glob("*.md"))
    check("paper_tables", len(tables) >= 12, len(tables))
    check("paper_figures", len(figures) >= 10 and any(path.name == "representative_failure_montage.png" for path in figures), len(figures))
    check("manuscript_sections", len(manuscript) == 4, len(manuscript))
    text = "\n".join(path.read_text(encoding="utf-8") for path in manuscript)
    check("corrected_claim_consistency", "all corrected external-background evaluations passed" in text and "five-seed confirmation was not authorized" in text.lower(), "corrected stress and stop claims")
    diagnostic_caveat = (
        "post-hoc diagnostics" in text
        and "do not replace the preregistered global operating point" in text
    )
    check("oracle_labeling", diagnostic_caveat, "diagnostic caveats")
    check("candidate_coverage_terminology", "correct-class recall was" not in text.lower() and "candidate coverage" in text.lower(), "coverage is distinct from metric recall")
    check("failed_recovery_reported", "failed to rescue any seed" in text.lower(), "per-class and raw-score result")

    writing_freeze = json.loads((root / "final_analysis/writing_freeze_analysis.json").read_text())
    headline = writing_freeze.get("headline") or {}
    check(
        "writing_freeze_conclusion",
        writing_freeze.get("status") == "pass"
        and writing_freeze.get("stop_recommendation") == "freeze_p2_and_write"
        and headline.get("per_class_product_rescues_all_seeds") is False
        and headline.get("raw_score_rescues_all_event_aux_seeds") is False,
        writing_freeze.get("conclusion"),
    )
    check(
        "unique_headline_coverage",
        abs(float(headline.get("correct_class_candidate_coverage_at_001", -1)) - 0.9569190600522193) <= 1e-12,
        headline.get("correct_class_candidate_coverage_at_001"),
    )
    raw_stress = json.loads(
        (root / "calibration/per_class_raw_event_aux_stress_fpr010.json").read_text()
    )
    check(
        "direct_raw_external_background_inference",
        len(raw_stress) == 6
        and all(row.get("background_manifest") for row in raw_stress)
        and all(int(row["test_at_thresholds"]["background_samples"]) == 730 for row in raw_stress),
        {"runs": len(raw_stress), "denominators": sorted({row["test_at_thresholds"]["background_samples"] for row in raw_stress})},
    )
    source_files = (root / "provenance/p2_source_files.txt").read_text(encoding="utf-8").splitlines()
    required_sources = {"p2/writing_freeze.py", "p2/class_collapse_audit.py", "scripts/summarization/finalize_p2_writing_freeze.py"}
    check("reconstructable_source_snapshot", required_sources <= set(source_files) and (root / "provenance/p2_source_snapshot.tar.gz").stat().st_size > 0, sorted(required_sources))
    reproduce = (root / "REPRODUCE_ANALYSIS.md").read_text(encoding="utf-8")
    check("fresh_directory_reproduction", "test ! -e" in reproduce and "REGEN_DIR" in reproduce, "fresh output guard")

    run = json.loads((root / "run.json").read_text())
    check("run_manifest", run.get("status") == "complete" and run.get("training_performed") is False and run.get("recovery_result") == "no_seed_matrix_rescued" and bool(run.get("repositories")), {"status": run.get("status"), "training": run.get("training_performed"), "recovery": run.get("recovery_result")})
    passed = sum(item["status"] == "pass" for item in checks)
    return {"status": "pass" if passed == len(checks) else "fail", "passed": passed, "total": len(checks), "checks": checks}


def render_audit(report: dict[str, Any]) -> str:
    lines = ["# P2 Final Class-Collapse Evidence Audit", "", f"Status: **{report['status']}**", "", f"Checks passed: {report.get('passed', 0)}/{report.get('total', len(report['checks']))}", "", "| Check | Status | Detail |", "|---|---|---|"]
    for item in report["checks"]:
        detail = json.dumps(item["detail"], sort_keys=True).replace("|", "\\|")
        lines.append(f"| {item['name']} | {item['status']} | {detail} |")
    return "\n".join(lines) + "\n"
