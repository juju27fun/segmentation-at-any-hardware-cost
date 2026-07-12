import json
from pathlib import Path

from scripts.audit.audit_p2_final_evidence import audit


def _write(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_final_evidence_audit_passes_complete_bundle(tmp_path: Path):
    factorial = tmp_path / "factorial"
    final = tmp_path / "final"
    provenance = tmp_path / "provenance.json"
    variants = ("plain", "scale_only")
    seeds = (7, 11, 42, 99, 123)

    _write(factorial / "run.json", {"status": "complete", "kind": "p2_final_objective_factorial"})
    _write(factorial / "final_objective_selection.json", {"status": "pass", "paired_effects": [{}] * 5})
    _write(
        factorial / "final_protocol_audit.json",
        {"status": "pass", "cells": [{"status": "pass"}] * 12},
    )
    _write(final / "run.json", {"status": "complete", "kind": "p2_final_confirmation"})
    _write(
        final / "final_objective_selection.json",
        {"status": "pass", "selected_variant": "scale_only", "comparator_variant": "plain"},
    )
    _write(
        final / "final_protocol_audit.json",
        {
            "status": "pass",
            "cells": [
                {"variant": variant, "seed": seed, "status": "pass"}
                for variant in variants
                for seed in seeds
            ],
        },
    )
    for variant in variants:
        for seed in seeds:
            _write(final / "runs" / f"{variant}-{seed}.json", {})
            (final / f"{variant}-{seed}_best.pth").write_bytes(b"x")
    _write(final / "calibrated_thresholds_final_standard.json", [])
    _write(final / "calibrated_thresholds_final_stress.json", [])
    _write(
        final / "final_analysis" / "final_diagnostics_summary.json",
        {"status": "pass", "missing_cells": [], "aggregates": [{"class_collapse": False}]},
    )
    _write(
        final / "final_analysis" / "final_decision.json",
        {
            "status": "final",
            "disposition": "accept_final_candidate",
            "p1_comparison": {"selected_latency": {"status": "measured", "samples": 250}},
            "resources": {"status": "complete"},
        },
    )
    (final / "final_analysis" / "FINAL_DECISION.md").write_text("# Final\n", encoding="utf-8")
    (final / "final_analysis" / "REPRODUCE_SUMMARIES.md").write_text("# Reproduce\n", encoding="utf-8")
    (final / "artifact_inventory.sha256").write_text("abc file\n", encoding="utf-8")
    for name in (
        "p2_source.tar.gz",
        "detseg_source.tar.gz",
        "benchmark_p1_p2_p3_end_to_end_latency.py",
        "workspace_git_revision.txt",
        "p2_git_revision.txt",
        "p2_git_status.txt",
        "source_inventory.sha256",
    ):
        (final / "final_analysis" / "code_snapshot" / name).parent.mkdir(parents=True, exist_ok=True)
        (final / "final_analysis" / "code_snapshot" / name).write_bytes(b"evidence")
    _write(
        provenance,
        {
            "status": "pass",
            "source_label_rows_checked": 2888,
            "source_label_rows_matched": 2888,
        },
    )

    report = audit(final, factorial, provenance)

    assert report["status"] == "pass"
    assert report["failures"] == []


def test_final_evidence_audit_fails_without_decision_and_inventory(tmp_path: Path):
    report = audit(tmp_path / "final", tmp_path / "factorial", tmp_path / "provenance.json")

    assert report["status"] == "fail"
    failed = {row["check"] for row in report["failures"]}
    assert "definitive_decision_json" in failed
    assert "artifact_inventory" in failed


def test_final_evidence_audit_accepts_documented_bounded_conclusion(tmp_path: Path):
    factorial = tmp_path / "factorial"
    final = tmp_path / "final"
    provenance = tmp_path / "provenance.json"
    variants = ("plain", "scale_event")
    seeds = (7, 11, 42, 99, 123)

    _write(factorial / "run.json", {"status": "complete", "kind": "p2_final_objective_factorial"})
    _write(factorial / "final_objective_selection.json", {"status": "bounded", "paired_effects": [{}] * 5})
    _write(factorial / "final_protocol_audit.json", {"status": "pass", "cells": [{}] * 12})
    _write(final / "run.json", {"status": "complete", "kind": "p2_final_confirmation"})
    _write(
        final / "final_objective_selection.json",
        {"status": "bounded", "selected_variant": "plain", "comparator_variant": "scale_event"},
    )
    _write(
        final / "final_protocol_audit.json",
        {
            "status": "pass",
            "cells": [
                {"variant": variant, "seed": seed, "status": "pass"}
                for variant in variants
                for seed in seeds
            ],
        },
    )
    for variant in variants:
        for seed in seeds:
            _write(final / "runs" / f"{variant}-{seed}.json", {})
            (final / f"{variant}-{seed}_best.pth").write_bytes(b"x")
    _write(final / "calibrated_thresholds_final_standard.json", [])
    _write(final / "calibrated_thresholds_final_stress.json", [])
    _write(
        final / "final_analysis" / "final_diagnostics_summary.json",
        {
            "status": "pass",
            "missing_cells": [],
            "aggregates": [{"variant": variant, "class_collapse": True} for variant in variants],
        },
    )
    _write(
        final / "final_analysis" / "final_decision.json",
        {
            "status": "final",
            "disposition": "bounded_reference_reject_strong_claim",
            "p1_comparison": {"selected_latency": {"status": "measured", "samples": 250}},
            "resources": {"status": "complete"},
        },
    )
    (final / "final_analysis" / "FINAL_DECISION.md").write_text("# Final\n", encoding="utf-8")
    (final / "final_analysis" / "REPRODUCE_SUMMARIES.md").write_text("# Reproduce\n", encoding="utf-8")
    (final / "artifact_inventory.sha256").write_text("abc file\n", encoding="utf-8")
    for name in (
        "p2_source.tar.gz",
        "detseg_source.tar.gz",
        "benchmark_p1_p2_p3_end_to_end_latency.py",
        "workspace_git_revision.txt",
        "p2_git_revision.txt",
        "p2_git_status.txt",
        "source_inventory.sha256",
    ):
        (final / "final_analysis" / "code_snapshot" / name).parent.mkdir(parents=True, exist_ok=True)
        (final / "final_analysis" / "code_snapshot" / name).write_bytes(b"evidence")
    _write(
        provenance,
        {"status": "pass", "source_label_rows_checked": 2888, "source_label_rows_matched": 2888},
    )

    report = audit(final, factorial, provenance)

    assert report["status"] == "pass"
