#!/usr/bin/env python3
"""Choose P2 operating thresholds on validation and report test metrics."""

from __future__ import annotations

import argparse
import csv
import json
import pathlib
from P2.p2.bootstrap import ensure_p1_on_path

ensure_p1_on_path()

from P2.p2.calibration import choose_threshold, metrics_at  # noqa: E402
from P2.p2.thresholding import collect_predictions  # noqa: E402

def calibrate_run(
    output_dir: pathlib.Path,
    run_path: pathlib.Path,
    thresholds: list[float],
    max_background_fpr: float,
    batch_size: int,
    event_aux_score_mode_override: str | None = None,
) -> dict:
    run = json.loads(run_path.read_text(encoding="utf-8"))
    checkpoint = output_dir / f"{run['run_tag']}_best.pth"
    min_score = min(thresholds)
    val = collect_predictions(
        run,
        checkpoint,
        min_score=min_score,
        batch_size=batch_size,
        split="val",
        event_aux_score_mode_override=event_aux_score_mode_override,
    )
    test = collect_predictions(
        run,
        checkpoint,
        min_score=min_score,
        batch_size=batch_size,
        split="test",
        event_aux_score_mode_override=event_aux_score_mode_override,
    )
    val_rows = [metrics_at(val, threshold) for threshold in thresholds]
    chosen_val, selection_status = choose_threshold(val_rows, max_background_fpr)
    chosen_threshold = float(chosen_val["threshold"])
    test_row = metrics_at(test, chosen_threshold)
    return {
        "run_tag": run["run_tag"],
        "channels": run.get("channels"),
        "event_aux_score_mode": event_aux_score_mode_override or run.get("event_aux_score_mode", "none"),
        "max_background_fpr": max_background_fpr,
        "selection_status": selection_status,
        "chosen_threshold": chosen_threshold,
        "val_at_threshold": chosen_val,
        "test_at_threshold": test_row,
        "val_sweep": val_rows,
    }


def _write_csv(path: pathlib.Path, reports: list[dict]) -> None:
    fields = [
        "run_tag",
        "selection_status",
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
                    "selection_status": report["selection_status"],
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
        "| Run | Status | Threshold | Val Recall | Val FPR | Test mAP@0.5 | Test Event AP | Test Recall | Test FPR |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for report in reports:
        val = report["val_at_threshold"]
        test = report["test_at_threshold"]
        lines.append(
            "| "
            + " | ".join(
                [
                    report["run_tag"],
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
    parser.add_argument("--thresholds", default="0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9")
    parser.add_argument("--max-background-fpr", type=float, default=0.05)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--event-aux-score-mode-override",
        choices=["none", "product", "sqrt_product", "gate"],
        default=None,
        help="Override auxiliary score mode for all event-aux checkpoints without retraining.",
    )
    parser.add_argument("--output-suffix", default="", help="Suffix appended to output filenames.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = pathlib.Path(args.output_dir)
    thresholds = [float(item) for item in args.thresholds.split(",") if item.strip()]
    reports = [
        calibrate_run(
            output_dir,
            path,
            thresholds,
            args.max_background_fpr,
            args.batch_size,
            event_aux_score_mode_override=args.event_aux_score_mode_override,
        )
        for path in sorted((output_dir / "runs").glob("*.json"))
    ]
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
