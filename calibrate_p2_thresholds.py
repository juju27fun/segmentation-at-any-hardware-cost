#!/usr/bin/env python3
"""Choose P2 operating thresholds on validation and report test metrics."""

from __future__ import annotations

import argparse
import csv
import json
import pathlib
import re
from P2.p2.bootstrap import ensure_p1_on_path

ensure_p1_on_path()

from P2.p2.calibration import choose_threshold, metrics_at  # noqa: E402
from P2.p2.thresholding import collect_predictions  # noqa: E402


def _parse_float_list(value: str) -> list[float]:
    return [float(item) for item in value.split(",") if item.strip()]


def calibrate_run(
    checkpoint_dir: pathlib.Path,
    run_path: pathlib.Path,
    thresholds: list[float],
    max_background_fprs: list[float],
    batch_size: int,
    event_aux_score_mode_override: str | None = None,
    event_aux_gate_threshold_override: float | None = None,
    nms_iou: float = 0.5,
    topk_per_level: int = 200,
    max_per_signal: int = 100,
    background_manifest: pathlib.Path | None = None,
    repo_root: pathlib.Path | None = None,
) -> dict:
    run = json.loads(run_path.read_text(encoding="utf-8"))
    checkpoint = checkpoint_dir / f"{run['run_tag']}_best.pth"
    min_score = min(thresholds)
    val = collect_predictions(
        run,
        checkpoint,
        min_score=min_score,
        batch_size=batch_size,
        split="val",
        event_aux_score_mode_override=event_aux_score_mode_override,
        event_aux_gate_threshold_override=event_aux_gate_threshold_override,
        nms_iou=nms_iou,
        topk_per_level=topk_per_level,
        max_per_signal=max_per_signal,
        background_manifest=background_manifest,
        repo_root=repo_root,
    )
    test = collect_predictions(
        run,
        checkpoint,
        min_score=min_score,
        batch_size=batch_size,
        split="test",
        event_aux_score_mode_override=event_aux_score_mode_override,
        event_aux_gate_threshold_override=event_aux_gate_threshold_override,
        nms_iou=nms_iou,
        topk_per_level=topk_per_level,
        max_per_signal=max_per_signal,
        background_manifest=background_manifest,
        repo_root=repo_root,
    )
    val_rows = [metrics_at(val, threshold) for threshold in thresholds]
    reports = []
    for max_background_fpr in max_background_fprs:
        chosen_val, selection_status = choose_threshold(val_rows, max_background_fpr)
        chosen_threshold = float(chosen_val["threshold"])
        test_row = metrics_at(test, chosen_threshold)
        reports.append(
            {
                "run_tag": run["run_tag"],
                "channels": run.get("channels"),
                "event_aux_score_mode": event_aux_score_mode_override or run.get("event_aux_score_mode", "none"),
                "event_aux_gate_threshold": (
                    float(event_aux_gate_threshold_override)
                    if event_aux_gate_threshold_override is not None
                    else float(run.get("event_aux_gate_threshold", 0.5))
                ),
                "max_background_fpr": float(max_background_fpr),
                "nms_iou": float(nms_iou),
                "topk_per_level": int(topk_per_level),
                "max_per_signal": int(max_per_signal),
                "selection_status": selection_status,
                "chosen_threshold": chosen_threshold,
                "val_at_threshold": chosen_val,
                "test_at_threshold": test_row,
                "val_sweep": val_rows,
                "background_manifest": str(background_manifest) if background_manifest else None,
            }
        )
    return reports


def _write_csv(path: pathlib.Path, reports: list[dict]) -> None:
    fields = [
        "run_tag",
        "max_background_fpr",
        "selection_status",
        "event_aux_score_mode",
        "event_aux_gate_threshold",
        "nms_iou",
        "topk_per_level",
        "max_per_signal",
        "chosen_threshold",
        "val_known_mAP@0.5",
        "val_event_AP@0.5",
        "val_event_recall@0.5",
        "val_background_fpr",
        "test_known_mAP@0.5",
        "test_event_AP@0.5",
        "test_event_recall@0.5",
        "test_background_fpr",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for report in reports:
            val = report["val_at_threshold"]
            test = report["test_at_threshold"]
            writer.writerow(
                {
                    "run_tag": report["run_tag"],
                    "max_background_fpr": report["max_background_fpr"],
                    "selection_status": report["selection_status"],
                    "event_aux_score_mode": report["event_aux_score_mode"],
                    "event_aux_gate_threshold": report["event_aux_gate_threshold"],
                    "nms_iou": report["nms_iou"],
                    "topk_per_level": report["topk_per_level"],
                    "max_per_signal": report["max_per_signal"],
                    "chosen_threshold": report["chosen_threshold"],
                    "val_known_mAP@0.5": val["known_mAP@0.5"],
                    "val_event_AP@0.5": val["event_AP@0.5"],
                    "val_event_recall@0.5": val["event_recall@0.5"],
                    "val_background_fpr": val["background_fpr"],
                    "test_known_mAP@0.5": test["known_mAP@0.5"],
                    "test_event_AP@0.5": test["event_AP@0.5"],
                    "test_event_recall@0.5": test["event_recall@0.5"],
                    "test_background_fpr": test["background_fpr"],
                }
            )


def _write_markdown(path: pathlib.Path, reports: list[dict]) -> None:
    lines = [
        "# P2 Calibrated Thresholds",
        "",
        "Threshold is selected on validation, then reported on test.",
        "",
        "| Run | Target FPR | Status | Threshold | Val Recall | Val FPR | Test mAP@0.5 | Test Event AP | Test Recall | Test FPR |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for report in reports:
        val = report["val_at_threshold"]
        test = report["test_at_threshold"]
        lines.append(
            "| "
            + " | ".join(
                [
                    report["run_tag"],
                    f"{report['max_background_fpr']:.3f}",
                    report["selection_status"],
                    f"{report['chosen_threshold']:.2f}",
                    f"{val['event_recall@0.5']:.3f}",
                    "-" if val["background_fpr"] is None else f"{val['background_fpr']:.3f}",
                    f"{test['known_mAP@0.5']:.3f}",
                    f"{test['event_AP@0.5']:.3f}",
                    f"{test['event_recall@0.5']:.3f}",
                    "-" if test["background_fpr"] is None else f"{test['background_fpr']:.3f}",
                ]
            )
            + " |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--runs-dir",
        default=None,
        help="Directory containing run JSON files. Defaults to OUTPUT_DIR/runs.",
    )
    parser.add_argument(
        "--checkpoint-dir",
        default=None,
        help="Directory containing *_best.pth checkpoints. Defaults to OUTPUT_DIR.",
    )
    parser.add_argument(
        "--run-tag-regex",
        default=None,
        help="Optional regex filter applied to run_tag before calibration.",
    )
    parser.add_argument("--thresholds", default="0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9")
    parser.add_argument(
        "--max-background-fpr",
        default="0.05",
        help="Single target FPR or comma-separated targets, e.g. 0.01,0.05,0.1.",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--event-aux-score-mode-override",
        choices=["none", "product", "sqrt_product", "gate"],
        default=None,
        help="Override auxiliary score mode for all event-aux checkpoints without retraining.",
    )
    parser.add_argument(
        "--event-aux-gate-threshold-override",
        type=float,
        default=None,
        help="Override event gate threshold for all event-aux checkpoints without retraining.",
    )
    parser.add_argument("--nms-iou", type=float, default=0.5)
    parser.add_argument("--topk-per-level", type=int, default=200)
    parser.add_argument("--max-per-signal", type=int, default=100)
    parser.add_argument(
        "--background-manifest",
        default=None,
        help="Optional CSV of external background rows. Rows with split=val/test and source_kind=background are appended to that split.",
    )
    parser.add_argument("--output-suffix", default="", help="Suffix appended to output filenames.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = pathlib.Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    runs_dir = pathlib.Path(args.runs_dir) if args.runs_dir else output_dir / "runs"
    checkpoint_dir = pathlib.Path(args.checkpoint_dir) if args.checkpoint_dir else output_dir
    background_manifest = pathlib.Path(args.background_manifest) if args.background_manifest else None
    repo_root = pathlib.Path.cwd()
    thresholds = [float(item) for item in args.thresholds.split(",") if item.strip()]
    run_paths = []
    pattern = re.compile(args.run_tag_regex) if args.run_tag_regex else None
    for path in sorted(runs_dir.glob("*.json")):
        if pattern is None:
            run_paths.append(path)
            continue
        run = json.loads(path.read_text(encoding="utf-8"))
        if pattern.search(str(run.get("run_tag", ""))):
            run_paths.append(path)
    max_background_fprs = _parse_float_list(str(args.max_background_fpr))
    reports = []
    for path in run_paths:
        reports.extend(
            calibrate_run(
                checkpoint_dir,
                path,
                thresholds,
                max_background_fprs,
                args.batch_size,
                event_aux_score_mode_override=args.event_aux_score_mode_override,
                event_aux_gate_threshold_override=args.event_aux_gate_threshold_override,
                nms_iou=args.nms_iou,
                topk_per_level=args.topk_per_level,
                max_per_signal=args.max_per_signal,
                background_manifest=background_manifest,
                repo_root=repo_root,
            )
        )
    suffix = str(args.output_suffix)
    (output_dir / f"calibrated_thresholds{suffix}.json").write_text(
        json.dumps(reports, indent=2),
        encoding="utf-8",
    )
    _write_csv(output_dir / f"calibrated_thresholds{suffix}.csv", reports)
    _write_markdown(output_dir / f"calibrated_thresholds{suffix}.md", reports)
    print(json.dumps({"status": "ok", "runs": len(reports)}, indent=2))


if __name__ == "__main__":
    main()
