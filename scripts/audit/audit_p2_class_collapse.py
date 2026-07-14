#!/usr/bin/env python3
"""Audit P2 class collapse across the frozen twelve-checkpoint factorial."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from p2.class_collapse_audit import audit_checkpoint, json_safe, summarize_audits, write_csv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--factorial-root", type=Path, required=True)
    parser.add_argument(
        "--calibration",
        "--corrected-stress-calibration",
        dest="calibration",
        type=Path,
        required=True,
    )
    parser.add_argument("--external-background-manifest", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--target-fpr", type=float, default=0.10)
    parser.add_argument("--low-score", type=float, default=0.01)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--run-tag", action="append", default=[])
    parser.add_argument("--expected-run-count", type=int, default=12)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    partial_dir = args.output_dir / "per_run"
    partial_dir.mkdir(parents=True, exist_ok=True)
    calibrations = json.loads(args.calibration.read_text(encoding="utf-8"))
    thresholds = {
        str(row["run_tag"]): float(row["chosen_threshold"])
        for row in calibrations
        if abs(float(row["max_background_fpr"]) - args.target_fpr) <= 1e-12
    }
    reports = []
    run_paths = sorted((args.factorial_root / "runs").glob("*.json"))
    if args.run_tag:
        selected = set(args.run_tag)
        run_paths = [path for path in run_paths if json.loads(path.read_text())["run_tag"] in selected]
    for run_path in run_paths:
        run = json.loads(run_path.read_text(encoding="utf-8"))
        run_tag = str(run["run_tag"])
        partial = partial_dir / f"{run_tag}.json"
        if partial.is_file():
            report = json.loads(partial.read_text(encoding="utf-8"))
        else:
            report = audit_checkpoint(
                run=run,
                checkpoint=args.factorial_root / f"{run_tag}_best.pth",
                frozen_threshold=thresholds[run_tag],
                external_manifest=args.external_background_manifest,
                repo_root=args.repo_root,
                low_score=args.low_score,
                batch_size=args.batch_size,
            )
            partial.write_text(json.dumps(json_safe(report), indent=2) + "\n", encoding="utf-8")
        reports.append(report)
        print(json.dumps({"run_tag": run_tag, "events": len(report["event_rows"]), "backgrounds": len(report["background_rows"])}), flush=True)

    summary = summarize_audits(reports, expected_runs=args.expected_run_count)
    write_csv(args.output_dir / "collapse_event_rows.csv", summary["event_rows"])
    write_csv(args.output_dir / "event_sample_rows.csv", summary["event_sample_rows"])
    write_csv(args.output_dir / "background_event_rows.csv", summary["background_rows"])
    write_csv(args.output_dir / "collapse_summary_by_run.csv", summary["run_summaries"])
    write_csv(args.output_dir / "collapse_summary_by_variant.csv", summary["variant_summaries"])
    write_csv(args.output_dir / "class_score_quantiles.csv", summary["score_quantiles"])
    write_csv(args.output_dir / "threshold_class_recall.csv", summary["threshold_rows"])
    write_csv(args.output_dir / "background_score_quantiles.csv", summary["background_quantiles"])
    write_csv(args.output_dir / "event_vs_class_detection.csv", summary["event_vs_class"])
    compact = {
        key: value
        for key, value in summary.items()
        if key not in {"event_rows", "event_sample_rows", "background_rows"}
    }
    (args.output_dir / "class_collapse_raw_summary.json").write_text(
        json.dumps(json_safe(compact), indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"status": summary["status"], "runs": len(reports), "output_dir": str(args.output_dir)}))
    if summary["status"] != "pass" and not args.run_tag:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
