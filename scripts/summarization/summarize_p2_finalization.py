#!/usr/bin/env python3
"""Audit and select the predeclared internal P2 objective matrix."""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from p2.finalization import (
    audit_runs,
    load_calibration_rows,
    select_finalists,
    summarize_final_diagnostics,
    write_json,
)


def _seeds(value: str) -> list[int]:
    return [int(item) for item in value.replace(",", " ").split() if item]


def _git_revision(path: Path) -> dict[str, object]:
    prefix = ["git", "-c", "safe.directory=*", "-C", str(path)]
    revision = subprocess.check_output([*prefix, "rev-parse", "HEAD"], text=True).strip()
    dirty = bool(subprocess.check_output([*prefix, "status", "--porcelain"], text=True).strip())
    return {"commit": revision, "dirty": dirty}


def _write_markdown(report: dict, path: Path) -> None:
    fmt = lambda value: "NA" if value is None else f"{float(value):.3f}"
    lines = [
        "# P2 Final Objective Selection",
        "",
        f"- status: `{report['status']}`",
        f"- target FPR: {report['target_fpr']:.2f}",
        f"- seeds: {report['expected_seeds']}",
        f"- selected: `{report.get('selected_variant')}`",
        f"- comparator: `{report.get('comparator_variant')}`",
        f"- reason: `{report.get('selection_reason')}`",
        "",
        "| Variant | Eligible | mAP | Recall | Seed gap | Stress FPR max | Stress Wilson95 max | Failures |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for candidate in report["candidates"]:
        standard = candidate["standard"]
        map_stats = standard["known_mAP@0.5"]
        recall_stats = standard["event_recall@0.5"]
        lines.append(
            f"| {candidate['variant']} | {str(candidate['eligible']).lower()} | "
            f"{fmt(map_stats['mean'])} | {fmt(recall_stats['mean'])} | {fmt(map_stats['gap'])} | "
            f"{fmt(candidate['stress_background_fpr_max'])} | {fmt(candidate['stress_wilson95_max'])} | "
            f"{', '.join(candidate['failures']) or 'none'} |"
        )
    if report.get("paired_effects"):
        lines += [
            "",
            "## Paired Factorial Effects",
            "",
            "| Effect | Delta mAP | 95% half-width | Same direction | Delta recall | Delta FPR |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for effect in report["paired_effects"]:
            map_stats = effect["known_mAP@0.5"]
            lines.append(
                f"| {effect['effect']} | {fmt(map_stats['mean'])} | {fmt(map_stats['ci95_half'])} | "
                f"{str(map_stats['same_direction']).lower()} | "
                f"{fmt(effect['event_recall@0.5']['mean'])} | {fmt(effect['background_fpr']['mean'])} |"
            )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_diagnostics_markdown(report: dict, path: Path) -> None:
    lines = [
        "# P2 Final Failure Diagnostics",
        "",
        f"- status: `{report['status']}`",
        f"- missing cells: {len(report['missing_cells'])}",
        "",
        "| Variant | Seeds | mAP | Recall | AP 2um | AP 4um | AP 10um | Class errors | Event missed | Very-long mAP | Dominant failures |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    fmt = lambda value: "NA" if value is None else f"{float(value):.3f}"
    for row in report["aggregates"]:
        lines.append(
            f"| {row['variant']} | {len(row['seeds'])} | {fmt(row['known_mAP@0.5']['mean'])} | "
            f"{fmt(row['event_recall@0.5']['mean'])} | {fmt(row['ap_2um']['mean'])} | "
            f"{fmt(row['ap_4um']['mean'])} | {fmt(row['ap_10um']['mean'])} | "
            f"{fmt(row['known_cls_errors']['mean'])} | {fmt(row['event_missed']['mean'])} | "
            f"{fmt(row['very_long_mAP@0.5']['mean'])} | {', '.join(row['dominant_failures']) or 'none'} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, required=True)
    parser.add_argument("--expected-seeds", default="7,42,123")
    parser.add_argument("--expected-variants", default="plain,scale_only,event_only,scale_event")
    parser.add_argument("--allow-missing", action="store_true")
    parser.add_argument("--standard-calibration", type=Path)
    parser.add_argument("--stress-calibration", type=Path)
    parser.add_argument("--diagnostics-dir", type=Path)
    parser.add_argument("--target-fpr", type=float, default=0.10)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    seeds = _seeds(args.expected_seeds)
    variants = [item.strip() for item in args.expected_variants.split(",") if item.strip()]
    audit = audit_runs(args.runs_dir, seeds, variants, allow_missing=args.allow_missing)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / "final_protocol_audit.json", audit)

    payload: dict = {"protocol_audit": audit}
    exit_status = audit["status"] in {"pass", "partial"} if args.allow_missing else audit["status"] == "pass"
    diagnostics = None
    if args.diagnostics_dir:
        diagnostics = summarize_final_diagnostics(args.diagnostics_dir, variants, seeds)
        payload["diagnostics"] = diagnostics
        write_json(args.output_dir / "final_diagnostics_summary.json", diagnostics)
        _write_diagnostics_markdown(diagnostics, args.output_dir / "FINAL_DIAGNOSTICS.md")
        exit_status = exit_status and diagnostics["status"] == "pass"
    if args.standard_calibration or args.stress_calibration:
        if not args.standard_calibration or not args.stress_calibration:
            parser.error("--standard-calibration and --stress-calibration must be provided together")
        standard = load_calibration_rows(args.standard_calibration, args.target_fpr)
        stress = load_calibration_rows(args.stress_calibration, args.target_fpr)
        selection = select_finalists(
            standard,
            stress,
            seeds,
            target_fpr=args.target_fpr,
            diagnostics=diagnostics,
        )
        payload["selection"] = selection
        write_json(args.output_dir / "final_objective_selection.json", selection)
        _write_markdown(selection, args.output_dir / "FINAL_OBJECTIVE_SELECTION.md")
        write_json(
            args.output_dir / "run.json",
            {
                "schema_version": 1,
                "project": "segmentation-at-any-hardware-cost",
                "run_id": args.output_dir.name,
                "kind": (
                    "p2_final_objective_factorial"
                    if set(variants) == {"plain", "scale_only", "event_only", "scale_event"}
                    else "p2_final_confirmation"
                ),
                "dataset": "particles2snr-f-dual-clean-c1-yolo-4class@v1",
                "repositories": {
                    "workspace": _git_revision(Path.cwd()),
                    "segmentation-at-any-hardware-cost": _git_revision(Path(__file__).resolve().parents[2]),
                },
                "command": shlex.join(sys.argv),
                "status": "complete" if selection["status"] in {"pass", "bounded"} else "failed_selection",
                "created_at": datetime.now(timezone.utc).isoformat(),
                "target_fpr": args.target_fpr,
                "expected_seeds": seeds,
                "expected_variants": variants,
                "runs_dir": str(args.runs_dir),
                "standard_calibration": str(args.standard_calibration),
                "stress_calibration": str(args.stress_calibration),
                "protocol_audit": "final_protocol_audit.json",
                "selection": "final_objective_selection.json",
                "selected_variant": selection.get("selected_variant"),
                "comparator_variant": selection.get("comparator_variant"),
            },
        )
        exit_status = exit_status and selection["status"] in {"pass", "bounded"}

    print(json.dumps({"status": "pass" if exit_status else "fail", **payload}, indent=2))
    if not exit_status:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
