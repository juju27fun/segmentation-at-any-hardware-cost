#!/usr/bin/env python3
"""Threshold sweep diagnostics for trained P2 detectors."""

from __future__ import annotations

import argparse
import json
import pathlib
from P2.p2.bootstrap import ensure_p1_on_path

ensure_p1_on_path()

from P2.p2.thresholding import (  # noqa: E402
    class_agnostic_preds,
    collect_predictions,
    event_recall_at_iou,
    filter_preds,
    score_quantiles,
)
from detseg.metrics import compute_map1d  # noqa: E402


def evaluate_run(
    output_dir: pathlib.Path,
    run_path: pathlib.Path,
    thresholds: list[float],
    batch_size: int,
    event_aux_score_mode_override: str | None = None,
) -> dict:
    run = json.loads(run_path.read_text(encoding="utf-8"))
    checkpoint = output_dir / f"{run['run_tag']}_best.pth"
    min_score = min(thresholds)
    collected = collect_predictions(
        run,
        checkpoint,
        min_score=min_score,
        batch_size=batch_size,
        event_aux_score_mode_override=event_aux_score_mode_override,
    )
    rows = []
    n_background = len(collected["background_scores"])
    for threshold in thresholds:
        preds = filter_preds(collected["preds"], threshold)
        known_map = compute_map1d(
            preds,
            collected["known_gts"],
            num_classes=3,
            iou_thresholds=(0.5,),
        )
        event_preds = class_agnostic_preds(preds)
        event_map = compute_map1d(
            event_preds,
            collected["event_gts"],
            num_classes=1,
            iou_thresholds=(0.5,),
        )
        bg_fp = sum(score >= threshold for score in collected["background_scores"])
        bg_fpr = bg_fp / n_background if n_background else None
        rows.append(
            {
                "threshold": threshold,
                "known_mAP@0.5": float(known_map["mAP@0.5"]),
                "event_AP@0.5": float(event_map["mAP@0.5"]),
                "event_recall@0.5": event_recall_at_iou(event_preds, collected["event_gts"]),
                "background_samples": n_background,
                "background_fp_samples": bg_fp,
                "background_fpr": bg_fpr,
            }
        )
    return {
        "run_tag": run["run_tag"],
        "channels": run.get("channels"),
        "event_aux_score_mode": event_aux_score_mode_override or run.get("event_aux_score_mode", "none"),
        "backgroundscore_quantiles": score_quantiles(collected["background_scores"]),
        "background_pred_count_quantiles": score_quantiles(collected["background_pred_counts"]),
        "thresholds": rows,
    }


def _write_csv(path: pathlib.Path, reports: list[dict]) -> None:
    fields = [
        "run_tag",
        "threshold",
        "known_mAP@0.5",
        "event_AP@0.5",
        "event_recall@0.5",
        "background_samples",
        "background_fp_samples",
        "background_fpr",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        import csv

        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for report in reports:
            for row in report["thresholds"]:
                writer.writerow({"run_tag": report["run_tag"], **row})


def _write_markdown(path: pathlib.Path, reports: list[dict]) -> None:
    lines = ["# P2 Threshold Diagnostics", ""]
    for report in reports:
        lines.extend(
            [
                f"## {report['run_tag']}",
                "",
                "| Threshold | Known mAP@0.5 | Event AP@0.5 | Event Recall@0.5 | Background FPR |",
                "|---:|---:|---:|---:|---:|",
            ]
        )
        for row in report["thresholds"]:
            lines.append(
                "| "
                + " | ".join(
                    [
                        f"{row['threshold']:.2f}",
                        f"{row['known_mAP@0.5']:.3f}",
                        f"{row['event_AP@0.5']:.3f}",
                        f"{row['event_recall@0.5']:.3f}",
                        "-" if row["background_fpr"] is None else f"{row['background_fpr']:.3f}",
                    ]
                )
                + " |"
            )
        lines.append("")
        lines.append(
            f"Background max-score quantiles for `{report['run_tag']}`: "
            f"`{json.dumps(report['backgroundscore_quantiles'])}`"
        )
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--thresholds", default="0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9")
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
        evaluate_run(
            output_dir,
            path,
            thresholds=thresholds,
            batch_size=args.batch_size,
            event_aux_score_mode_override=args.event_aux_score_mode_override,
        )
        for path in sorted((output_dir / "runs").glob("*.json"))
    ]
    suffix = str(args.output_suffix)
    (output_dir / f"threshold_diagnostics{suffix}.json").write_text(
        json.dumps(reports, indent=2),
        encoding="utf-8",
    )
    _write_csv(output_dir / f"threshold_diagnostics{suffix}.csv", reports)
    _write_markdown(output_dir / f"threshold_diagnostics{suffix}.md", reports)
    print(json.dumps({"status": "ok", "runs": len(reports)}, indent=2))


if __name__ == "__main__":
    main()
