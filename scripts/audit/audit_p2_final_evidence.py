#!/usr/bin/env python3
"""Audit the frozen P2 evidence bundle against the finalization contract."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _load(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def audit(final_dir: Path, factorial_dir: Path, provenance_audit: Path) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []

    def check(name: str, passed: bool, evidence: Any) -> None:
        checks.append({"check": name, "pass": bool(passed), "evidence": evidence})

    factorial_manifest = _load(factorial_dir / "run.json")
    factorial_selection = _load(factorial_dir / "final_objective_selection.json")
    factorial_protocol = _load(factorial_dir / "final_protocol_audit.json")
    check(
        "factorial_manifest",
        factorial_manifest.get("status") == "complete"
        and factorial_manifest.get("kind") == "p2_final_objective_factorial",
        {"status": factorial_manifest.get("status"), "kind": factorial_manifest.get("kind")},
    )
    check(
        "factorial_selection",
        factorial_selection.get("status") in {"pass", "bounded"},
        factorial_selection.get("status"),
    )
    check(
        "factorial_complete_12_cells",
        factorial_protocol.get("status") == "pass" and len(factorial_protocol.get("cells") or []) == 12,
        len(factorial_protocol.get("cells") or []),
    )
    check(
        "factorial_paired_effects",
        len(factorial_selection.get("paired_effects") or []) == 5,
        len(factorial_selection.get("paired_effects") or []),
    )

    manifest = _load(final_dir / "run.json")
    selection = _load(final_dir / "final_objective_selection.json")
    protocol = _load(final_dir / "final_protocol_audit.json")
    selected = selection.get("selected_variant")
    comparator = selection.get("comparator_variant")
    check(
        "final_manifest",
        manifest.get("status") == "complete" and manifest.get("kind") == "p2_final_confirmation",
        {"status": manifest.get("status"), "kind": manifest.get("kind")},
    )
    check("final_selection", selection.get("status") in {"pass", "bounded"}, selection.get("status"))
    check(
        "two_distinct_finalists",
        bool(selected and comparator and selected != comparator),
        {"selected": selected, "comparator": comparator},
    )
    expected_cells = {(variant, seed) for variant in (selected, comparator) for seed in (7, 11, 42, 99, 123)}
    actual_cells = {
        (row.get("variant"), row.get("seed"))
        for row in protocol.get("cells") or []
        if row.get("status") == "pass"
    }
    check(
        "five_seed_confirmation_10_cells",
        protocol.get("status") == "pass" and expected_cells == actual_cells,
        {"expected": len(expected_cells), "actual": len(actual_cells)},
    )
    run_jsons = list((final_dir / "runs").glob("*.json"))
    checkpoints = list(final_dir.glob("*_best.pth"))
    check("final_run_json_count", len(run_jsons) == 10, len(run_jsons))
    check("final_checkpoint_count", len(checkpoints) == 10, len(checkpoints))
    check(
        "standard_calibration",
        (final_dir / "calibrated_thresholds_final_standard.json").is_file(),
        str(final_dir / "calibrated_thresholds_final_standard.json"),
    )
    check(
        "stress_calibration",
        (final_dir / "calibrated_thresholds_final_stress.json").is_file(),
        str(final_dir / "calibrated_thresholds_final_stress.json"),
    )

    diagnostics = _load(final_dir / "final_analysis" / "final_diagnostics_summary.json")
    check("diagnostics_complete", diagnostics.get("status") == "pass", diagnostics.get("status"))
    check(
        "diagnostics_no_missing_cells",
        diagnostics.get("missing_cells") == [],
        diagnostics.get("missing_cells"),
    )
    collapse = [row.get("variant") for row in diagnostics.get("aggregates") or [] if row.get("class_collapse")]

    provenance = _load(provenance_audit)
    checked = int(provenance.get("source_label_rows_checked") or 0)
    matched = int(provenance.get("source_label_rows_matched") or 0)
    check(
        "corrected_provenance_2888",
        provenance.get("status") == "pass" and checked == 2888 and matched == 2888,
        {"status": provenance.get("status"), "checked": checked, "matched": matched},
    )

    decision_json = _load(final_dir / "final_analysis" / "final_decision.json")
    check("definitive_decision_json", decision_json.get("status") == "final", decision_json.get("status"))
    selected_latency = ((decision_json.get("p1_comparison") or {}).get("selected_latency") or {})
    check(
        "exact_selected_latency",
        selected_latency.get("status") == "measured" and int(selected_latency.get("samples") or 0) > 0,
        {"status": selected_latency.get("status"), "samples": selected_latency.get("samples")},
    )
    resources = decision_json.get("resources") or {}
    check("selected_resources_complete", resources.get("status") == "complete", resources.get("status"))
    source_dir = final_dir / "final_analysis" / "code_snapshot"
    required_sources = (
        "p2_source.tar.gz",
        "detseg_source.tar.gz",
        "benchmark_p1_p2_p3_end_to_end_latency.py",
        "workspace_git_revision.txt",
        "p2_git_revision.txt",
        "p2_git_status.txt",
        "source_inventory.sha256",
    )
    missing_sources = [name for name in required_sources if not (source_dir / name).is_file()]
    check("exact_source_snapshot", not missing_sources, missing_sources)
    bounded = selection.get("status") == "bounded"
    collapse_contract_pass = (
        (not bounded and not collapse and decision_json.get("disposition") == "accept_final_candidate")
        or (
            bounded
            and bool(collapse)
            and decision_json.get("disposition") == "bounded_reference_reject_strong_claim"
        )
    )
    check(
        "diagnostic_disposition_consistent",
        collapse_contract_pass,
        {
            "selection_status": selection.get("status"),
            "collapsed_variants": collapse,
            "disposition": decision_json.get("disposition"),
        },
    )
    check(
        "definitive_decision_markdown",
        (final_dir / "final_analysis" / "FINAL_DECISION.md").is_file(),
        str(final_dir / "final_analysis" / "FINAL_DECISION.md"),
    )
    check(
        "summary_regeneration_commands",
        (final_dir / "final_analysis" / "REPRODUCE_SUMMARIES.md").is_file(),
        str(final_dir / "final_analysis" / "REPRODUCE_SUMMARIES.md"),
    )
    inventory = final_dir / "artifact_inventory.sha256"
    check("artifact_inventory", inventory.is_file() and inventory.stat().st_size > 0, str(inventory))

    failures = [row for row in checks if not row["pass"]]
    return {
        "status": "pass" if not failures else "fail",
        "final_dir": str(final_dir),
        "factorial_dir": str(factorial_dir),
        "provenance_audit": str(provenance_audit),
        "checks": checks,
        "failures": failures,
    }


def audit_rejection(factorial_dir: Path, provenance_audit: Path) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []

    def check(name: str, passed: bool, evidence: Any) -> None:
        checks.append({"check": name, "pass": bool(passed), "evidence": evidence})

    manifest = _load(factorial_dir / "run.json")
    selection = _load(factorial_dir / "final_objective_selection.json")
    protocol = _load(factorial_dir / "final_protocol_audit.json")
    diagnostics = _load(factorial_dir / "final_diagnostics_summary.json")
    decision = _load(factorial_dir / "final_analysis" / "final_decision.json")
    candidates = selection.get("candidates") or []
    check(
        "factorial_rejection_manifest",
        manifest.get("kind") == "p2_final_objective_factorial"
        and manifest.get("status") == "complete"
        and manifest.get("study_outcome") == "reject_no_eligible_candidate_at_gate2",
        {"kind": manifest.get("kind"), "status": manifest.get("status"), "outcome": manifest.get("study_outcome")},
    )
    check(
        "complete_12_cell_protocol",
        protocol.get("status") == "pass" and len(protocol.get("cells") or []) == 12,
        {"status": protocol.get("status"), "cells": len(protocol.get("cells") or [])},
    )
    check("five_paired_effects", len(selection.get("paired_effects") or []) == 5, len(selection.get("paired_effects") or []))
    check(
        "no_eligible_candidate",
        selection.get("status") == "fail"
        and selection.get("selected_variant") is None
        and len(candidates) == 4
        and not any(candidate.get("eligible") for candidate in candidates),
        {"status": selection.get("status"), "selected": selection.get("selected_variant")},
    )
    wilson_failures = {
        candidate.get("variant"): [failure for failure in candidate.get("failures") or [] if "wilson95" in failure]
        for candidate in candidates
    }
    check("all_candidates_fail_wilson", len(wilson_failures) == 4 and all(wilson_failures.values()), wilson_failures)
    collapsed = [row.get("variant") for row in diagnostics.get("aggregates") or [] if row.get("class_collapse")]
    check(
        "complete_diagnostics_all_candidates_collapse",
        diagnostics.get("status") == "pass"
        and diagnostics.get("missing_cells") == []
        and set(collapsed) == {"plain", "scale_only", "event_only", "scale_event"},
        {"status": diagnostics.get("status"), "collapsed": collapsed},
    )
    check("standard_calibration", (factorial_dir / "calibrated_thresholds_final_standard.json").is_file(), "standard")
    check("stress_calibration", (factorial_dir / "calibrated_thresholds_final_stress.json").is_file(), "stress")
    check("run_json_count", len(list((factorial_dir / "runs").glob("*.json"))) == 12, len(list((factorial_dir / "runs").glob("*.json"))))
    check("checkpoint_count", len(list(factorial_dir.glob("*_best.pth"))) == 12, len(list(factorial_dir.glob("*_best.pth"))))

    provenance = _load(provenance_audit)
    checked = int(provenance.get("source_label_rows_checked") or 0)
    matched = int(provenance.get("source_label_rows_matched") or 0)
    check("corrected_provenance_2888", provenance.get("status") == "pass" and checked == matched == 2888, {"checked": checked, "matched": matched})
    check(
        "definitive_rejection",
        decision.get("status") == "final"
        and decision.get("disposition") == "reject_no_eligible_candidate_at_gate2"
        and decision.get("confirmation_status") == "not_authorized_by_gate2",
        {"status": decision.get("status"), "disposition": decision.get("disposition")},
    )
    for name in ("FINAL_DECISION.md", "REPRODUCE_SUMMARIES.md"):
        check(name, (factorial_dir / "final_analysis" / name).is_file(), name)
    source_dir = factorial_dir / "final_analysis" / "code_snapshot"
    required_sources = (
        "p2_source.tar.gz",
        "detseg_source.tar.gz",
        "benchmark_p1_p2_p3_end_to_end_latency.py",
        "workspace_git_revision.txt",
        "p2_git_revision.txt",
        "p2_git_status.txt",
        "source_inventory.sha256",
    )
    missing_sources = [name for name in required_sources if not (source_dir / name).is_file()]
    check("exact_source_snapshot", not missing_sources, missing_sources)
    inventory = factorial_dir / "artifact_inventory.sha256"
    check("artifact_inventory", inventory.is_file() and inventory.stat().st_size > 0, str(inventory))
    failures = [row for row in checks if not row["pass"]]
    return {
        "status": "pass" if not failures else "fail",
        "disposition": "factorial_rejection",
        "factorial_dir": str(factorial_dir),
        "provenance_audit": str(provenance_audit),
        "checks": checks,
        "failures": failures,
    }


def write(report: dict[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "final_evidence_audit.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    lines = [
        "# P2 Final Evidence Audit",
        "",
        f"- status: `{report['status']}`",
        f"- checks: {len(report['checks'])}",
        f"- failures: {len(report['failures'])}",
        "",
        "| Check | Pass | Evidence |",
        "|---|---:|---|",
    ]
    for row in report["checks"]:
        evidence = json.dumps(row["evidence"], sort_keys=True)
        lines.append(f"| {row['check']} | {str(row['pass']).lower()} | `{evidence}` |")
    (output_dir / "FINAL_EVIDENCE_AUDIT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final-dir", type=Path)
    parser.add_argument("--factorial-dir", type=Path, required=True)
    parser.add_argument("--provenance-audit", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--factorial-rejection", action="store_true")
    args = parser.parse_args()
    if args.factorial_rejection:
        report = audit_rejection(args.factorial_dir, args.provenance_audit)
        default_output = args.factorial_dir / "final_analysis"
    else:
        if args.final_dir is None:
            parser.error("--final-dir is required unless --factorial-rejection is used")
        report = audit(args.final_dir, args.factorial_dir, args.provenance_audit)
        default_output = args.final_dir / "final_analysis"
    write(report, args.output_dir or default_output)
    print(json.dumps({"status": report["status"], "failures": len(report["failures"])}, indent=2))
    if report["status"] != "pass":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
