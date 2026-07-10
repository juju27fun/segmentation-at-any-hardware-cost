#!/usr/bin/env python3
"""Summarize the P2 evidence gate outputs into a pass/fail report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _load_json_optional(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def _find_run(runs: list[dict], token: str) -> dict | None:
    matches = [run for run in runs if token in str(run.get("run_tag", ""))]
    if not matches:
        return None
    if len(matches) > 1:
        matches.sort(key=lambda run: str(run.get("run_tag", "")))
    return matches[0]


def _find_calibrated(reports: list[dict], token: str) -> dict | None:
    matches = [report for report in reports if token in str(report.get("run_tag", ""))]
    if not matches:
        return None
    if len(matches) > 1:
        matches.sort(key=lambda report: str(report.get("run_tag", "")))
    return matches[0]


def _metric(row: dict | None, key: str) -> float | None:
    if row is None:
        return None
    value = row.get(key)
    return None if value is None else float(value)


def _gate(name: str, passed: bool, value, required: str) -> dict:
    return {"gate": name, "pass": bool(passed), "value": value, "required": required}


def _diagnostic_for(output_dir: Path, token: str) -> dict | None:
    diagnostics_dir = output_dir / "diagnostics"
    if not diagnostics_dir.is_dir():
        return None
    matches = sorted(diagnostics_dir.glob(f"diagnostics_*{token}*_test.json"))
    if not matches:
        return None
    return _load_json(matches[0])


def _dominant_blocker(
    *,
    sanity_full_map: float | None,
    hard_full_42_fpr: float | None,
    delta: float | None,
    seed_gap: float | None,
    hard_full_42_recall: float | None,
    diagnostic: dict | None,
) -> dict:
    if sanity_full_map is None:
        return {"label": "sanity_gate", "evidence": {"sanity_full_mAP@0.5": sanity_full_map}}
    if hard_full_42_fpr is None or hard_full_42_fpr > 0.05:
        return {"label": "background_fpr", "evidence": {"hard_full_seed42_fpr": hard_full_42_fpr}}
    if hard_full_42_recall is None or hard_full_42_recall < 0.85:
        return {
            "label": "missed_events",
            "evidence": {
                "event_recall@0.5": hard_full_42_recall,
                "sanity_full_mAP@0.5": sanity_full_map,
            },
        }
    if delta is None or delta < 0.05:
        return {
            "label": "multimodal_delta",
            "evidence": {
                "full_minus_raw_mAP@0.5": delta,
                "sanity_full_mAP@0.5": sanity_full_map,
            },
        }
    if seed_gap is None or seed_gap > 0.10:
        return {
            "label": "seed_instability",
            "evidence": {
                "seed_gap": seed_gap,
                "sanity_full_mAP@0.5": sanity_full_map,
            },
        }
    if sanity_full_map < 0.85:
        return {"label": "sanity_gate", "evidence": {"sanity_full_mAP@0.5": sanity_full_map}}
    if diagnostic is not None:
        return diagnostic.get("dominant_failure", {"label": "diagnostics_present", "evidence": {}})
    return {"label": "diagnostics_missing", "evidence": {}}


def summarize(
    output_dir: Path,
    gate_dir: Path,
    suffix: str,
    sanity_cache: Path = Path("datasets/interim/segmentation-at-any-hardware-cost/p2_v3_multimodal_sanity_dual_clean_candidate_v0"),
    hard_cache: Path = Path("datasets/interim/segmentation-at-any-hardware-cost/p2_c1_multimodal_dual_clean_candidate_v0"),
    hard_augmentation_config: str | None = None,
) -> dict:
    runs_dir = output_dir / "runs"
    run_files = sorted(runs_dir.glob("*.json"))
    runs = [_load_json(path) for path in run_files]
    calibrated_path = output_dir / f"calibrated_thresholds{suffix}.json"
    calibrated = _load_json(calibrated_path) if calibrated_path.is_file() else []

    sanity_raw = _find_run(runs, "gate_sanity_raw_s42")
    sanity_full = _find_run(runs, "gate_sanity_full_s42")
    hard_raw_cal = _find_calibrated(calibrated, "gate_c1_raw_s42")
    hard_full_42_cal = _find_calibrated(calibrated, "gate_c1_full_candidate_s42")
    hard_full_123_cal = _find_calibrated(calibrated, "gate_c1_full_candidate_s123")

    source_v3 = _load_json_optional(gate_dir / "source_v3_preflight.json") or {}
    source_c1 = _load_json_optional(gate_dir / "source_c1_preflight.json") or {}
    sanity_cache_audit = _load_json_optional(sanity_cache / "feature_cache_audit.json") or {}
    hard_cache_audit = _load_json_optional(hard_cache / "feature_cache_audit.json") or {}
    hard_augmentation_audit = _load_json_optional(hard_cache / "augmentation_audit.json")

    sanity_full_map = _metric(sanity_full, "test_mAP@0.5")
    hard_raw_map = _metric(hard_raw_cal.get("test_at_threshold") if hard_raw_cal else None, "known_mAP@0.5")
    hard_full_42 = hard_full_42_cal.get("test_at_threshold") if hard_full_42_cal else None
    hard_full_123 = hard_full_123_cal.get("test_at_threshold") if hard_full_123_cal else None
    hard_full_42_map = _metric(hard_full_42, "known_mAP@0.5")
    hard_full_123_map = _metric(hard_full_123, "known_mAP@0.5")
    hard_full_42_fpr = _metric(hard_full_42, "background_fpr")
    hard_full_42_recall = _metric(hard_full_42, "event_recall@0.5")

    delta = None
    if hard_raw_map is not None and hard_full_42_map is not None:
        delta = hard_full_42_map - hard_raw_map
    seed_gap = None
    if hard_full_42_map is not None and hard_full_123_map is not None:
        seed_gap = abs(hard_full_42_map - hard_full_123_map)

    diagnostics = {
        "sanity_raw_s42": _diagnostic_for(output_dir, "gate_sanity_raw_s42"),
        "sanity_full_s42": _diagnostic_for(output_dir, "gate_sanity_full_s42"),
        "c1_raw_s42": _diagnostic_for(output_dir, "gate_c1_raw_s42"),
        "c1_full_s42": _diagnostic_for(output_dir, "gate_c1_full_candidate_s42"),
        "c1_full_s123": _diagnostic_for(output_dir, "gate_c1_full_candidate_s123"),
    }
    expected_diagnostics = len(runs)
    diagnostics_dir = output_dir / "diagnostics"
    present_diagnostics = (
        len(list(diagnostics_dir.glob("diagnostics_*_test.json")))
        if diagnostics_dir.is_dir()
        else 0
    )
    aggregate_artifacts = {
        "summary_csv": (output_dir / "summary.csv").is_file(),
        "leaderboard_md": (output_dir / "leaderboard.md").is_file(),
        "calibrated_thresholds_json": calibrated_path.is_file(),
    }

    gates = [
        _gate("aggregate_artifacts", all(aggregate_artifacts.values()), aggregate_artifacts, "all present"),
        _gate("source_v3_preflight", source_v3.get("status") == "pass", source_v3.get("status"), "pass"),
        _gate("source_c1_preflight", source_c1.get("status") == "pass", source_c1.get("status"), "pass"),
        _gate("sanity_cache", sanity_cache_audit.get("status") == "pass", sanity_cache_audit.get("status"), "pass"),
        _gate("hard_cache", hard_cache_audit.get("status") == "pass", hard_cache_audit.get("status"), "pass"),
        _gate("per_run_diagnostics", present_diagnostics == expected_diagnostics and expected_diagnostics > 0, f"{present_diagnostics}/{expected_diagnostics}", "one test diagnostic per run"),
        _gate("sanity_full_mAP@0.5", sanity_full_map is not None and sanity_full_map >= 0.85, sanity_full_map, ">= 0.85"),
        _gate("hard_full_seed42_fpr", hard_full_42_fpr is not None and hard_full_42_fpr <= 0.05, hard_full_42_fpr, "<= 0.05"),
        _gate("hard_full_vs_raw_delta", delta is not None and delta >= 0.05, delta, ">= 0.05"),
        _gate("hard_seed_gap", seed_gap is not None and seed_gap <= 0.10, seed_gap, "<= 0.10"),
    ]
    proof_gates = [
        _gate("proof_hard_mAP@0.5", hard_full_42_map is not None and hard_full_42_map >= 0.74, hard_full_42_map, ">= 0.74"),
        _gate("proof_event_recall", hard_full_42_recall is not None and hard_full_42_recall >= 0.85, hard_full_42_recall, ">= 0.85"),
        _gate("proof_background_fpr", hard_full_42_fpr is not None and hard_full_42_fpr <= 0.05, hard_full_42_fpr, "<= 0.05"),
    ]
    blocker = _dominant_blocker(
        sanity_full_map=sanity_full_map,
        hard_full_42_fpr=hard_full_42_fpr,
        delta=delta,
        seed_gap=seed_gap,
        hard_full_42_recall=hard_full_42_recall,
        diagnostic=diagnostics["c1_full_s42"],
    )
    return {
        "status": "pass" if all(item["pass"] for item in gates) else "fail",
        "proof_status": "pass" if all(item["pass"] for item in proof_gates) else "fail",
        "output_dir": str(output_dir),
        "candidate": {
            "hard_cache": str(hard_cache),
            "hard_augmentation_config": hard_augmentation_config or None,
            "hard_augmentation_audit_present": hard_augmentation_audit is not None,
            "hard_augmentation_audit": hard_augmentation_audit,
        },
        "runs": len(runs),
        "aggregate_artifacts": aggregate_artifacts,
        "diagnostics_present": {key: value is not None for key, value in diagnostics.items()},
        "dominant_blocker": blocker,
        "promotion_gates": gates,
        "proof_gates": proof_gates,
    }


def _write_markdown(path: Path, report: dict) -> None:
    candidate = report.get("candidate") or {}
    lines = [
        "# P2 Evidence Gate Summary",
        "",
        f"- promotion_status: {report['status']}",
        f"- proof_status: {report['proof_status']}",
        f"- runs: {report['runs']}",
        f"- hard_cache: {candidate.get('hard_cache')}",
        f"- hard_augmentation_config: {candidate.get('hard_augmentation_config')}",
        f"- dominant_blocker: {report['dominant_blocker']['label']}",
        "",
        "## Promotion Gates",
        "",
        "| Gate | Pass | Value | Required |",
        "|---|---:|---:|---|",
    ]
    for gate in report["promotion_gates"]:
        lines.append(f"| {gate['gate']} | {gate['pass']} | {gate['value']} | {gate['required']} |")
    lines.extend(["", "## Proof Gates", "", "| Gate | Pass | Value | Required |", "|---|---:|---:|---|"])
    for gate in report["proof_gates"]:
        lines.append(f"| {gate['gate']} | {gate['pass']} | {gate['value']} | {gate['required']} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="artifacts/segmentation-at-any-hardware-cost/p2_evidence_gate_dual_clean_candidate")
    parser.add_argument("--gate-dir", default="artifacts/segmentation-at-any-hardware-cost/gate")
    parser.add_argument("--calibration-suffix", default="_fpr005")
    parser.add_argument("--sanity-cache", default="datasets/interim/segmentation-at-any-hardware-cost/p2_v3_multimodal_sanity_dual_clean_candidate_v0")
    parser.add_argument("--hard-cache", default="datasets/interim/segmentation-at-any-hardware-cost/p2_c1_multimodal_dual_clean_candidate_v0")
    parser.add_argument("--hard-augmentation-config", default="")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    report = summarize(
        output_dir,
        Path(args.gate_dir),
        args.calibration_suffix,
        Path(args.sanity_cache),
        Path(args.hard_cache),
        args.hard_augmentation_config,
    )
    json_path = output_dir / "evidence_gate_summary.json"
    md_path = output_dir / "evidence_gate_summary.md"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    _write_markdown(md_path, report)
    print(json.dumps({"status": report["status"], "proof_status": report["proof_status"]}, indent=2))


if __name__ == "__main__":
    main()
