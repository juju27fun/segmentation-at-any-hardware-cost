#!/usr/bin/env python3
"""Generate diagnostic reports for one trained P2 run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from p2.diagnostics import (
    build_diagnostic_report,
    choose_run_duration_thresholds,
    choose_run_threshold,
    choose_run_thresholds,
    write_diagnostic_artifacts,
)
from p2.thresholding import collect_predictions


def _load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def diagnose(args: argparse.Namespace) -> dict:
    output_dir = Path(args.output_dir)
    run_path = Path(args.run_json)
    run = _load_json(run_path)
    run_tag = str(run["run_tag"])
    calibrated = (
        _load_json(Path(args.calibrated_thresholds))
        if args.calibrated_thresholds and Path(args.calibrated_thresholds).is_file()
        else []
    )
    if args.calibrated_target_fpr is not None:
        calibrated = [
            report
            for report in calibrated
            if abs(float(report.get("max_background_fpr", -1.0)) - args.calibrated_target_fpr) <= 1e-12
        ]
    per_class_calibrated = (
        _load_json(Path(args.per_class_calibrated_thresholds))
        if args.per_class_calibrated_thresholds and Path(args.per_class_calibrated_thresholds).is_file()
        else []
    )
    duration_calibrated = (
        _load_json(Path(args.duration_calibrated_thresholds))
        if args.duration_calibrated_thresholds and Path(args.duration_calibrated_thresholds).is_file()
        else []
    )
    per_class_thresholds = None
    duration_thresholds = None
    duration_edges = None
    if args.threshold_source == "per_class_calibrated":
        per_class_thresholds, source = choose_run_thresholds(
            run,
            run_tag,
            "calibrated",
            calibrated_reports=per_class_calibrated,
        )
        threshold = min(per_class_thresholds)
    elif args.threshold_source == "duration_calibrated":
        duration_thresholds, duration_edges, source = choose_run_duration_thresholds(
            run,
            run_tag,
            "calibrated",
            calibrated_reports=duration_calibrated,
        )
        threshold = min(duration_thresholds)
    else:
        threshold, source = choose_run_threshold(
            run,
            run_tag,
            args.threshold_source,
            calibrated_reports=calibrated,
        )
    checkpoint_dir = Path(args.checkpoint_dir) if args.checkpoint_dir else output_dir
    checkpoint = checkpoint_dir / f"{run_tag}_best.pth"
    collected = collect_predictions(
        run,
        checkpoint,
        min_score=threshold,
        batch_size=args.batch_size,
        split=args.split,
        event_aux_score_mode_override=args.event_aux_score_mode_override,
        event_aux_gate_threshold_override=args.event_aux_gate_threshold_override,
        event_class_aux_score_mode_override=args.event_class_aux_score_mode_override,
    )
    artifact_run_tag = f"{run_tag}{args.artifact_suffix}"
    report = build_diagnostic_report(
        run=run,
        run_tag=artifact_run_tag,
        split=args.split,
        collected=collected,
        threshold=threshold,
        threshold_source=source,
        per_class_thresholds=per_class_thresholds,
        duration_thresholds=duration_thresholds,
        duration_edges=duration_edges,
    )
    paths = write_diagnostic_artifacts(report, output_dir)
    return {"status": "ok", "run_tag": run_tag, "split": args.split, "paths": paths}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--checkpoint-dir", default=None)
    parser.add_argument("--run-json", required=True)
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument(
        "--threshold-source",
        choices=["calibrated", "per_class_calibrated", "duration_calibrated", "run"],
        default="calibrated",
        help="Use calibrated threshold when available, otherwise fallback to run score_thresh.",
    )
    parser.add_argument("--calibrated-thresholds", default=None)
    parser.add_argument(
        "--calibrated-target-fpr",
        type=float,
        default=None,
        help="Select this max_background_fpr row when a calibration file contains multiple targets.",
    )
    parser.add_argument("--per-class-calibrated-thresholds", default=None)
    parser.add_argument("--duration-calibrated-thresholds", default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--event-aux-score-mode-override",
        choices=["none", "product", "sqrt_product", "gate"],
        default=None,
    )
    parser.add_argument("--event-aux-gate-threshold-override", type=float, default=None)
    parser.add_argument(
        "--event-class-aux-score-mode-override",
        choices=["none", "product", "sqrt_product"],
        default=None,
    )
    parser.add_argument(
        "--artifact-suffix",
        default="",
        help="Suffix appended to diagnostic artifact run tags for post-hoc sweeps.",
    )
    return parser.parse_args()


def main() -> None:
    print(json.dumps(diagnose(parse_args()), indent=2))


if __name__ == "__main__":
    main()
