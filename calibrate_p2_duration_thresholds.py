#!/usr/bin/env python3
"""Choose predicted-duration-bin thresholds for P2 detectors."""

from __future__ import annotations

import argparse
import csv
import json
import pathlib
import re
from itertools import product

import numpy as np

from P2.p2.bootstrap import ensure_p1_on_path

ensure_p1_on_path()

from P2.p2.calibration import metrics_at_duration_thresholds  # noqa: E402
from P2.p2.thresholding import collect_predictions  # noqa: E402


BIN_LABELS = ("short", "medium", "long", "very_long")


def _duration_edges(collected: dict) -> list[float]:
    widths = [
        float(right) - float(left)
        for sample in collected["event_gts"]
        for _cid, left, right in sample
    ]
    if not widths:
        return [1000.0, 1500.0, 2000.0]
    arr = np.asarray(widths, dtype=np.float64)
    return [float(value) for value in np.quantile(arr, [0.25, 0.50, 0.75])]


def _candidate_thresholds(base_thresholds: list[float], reliefs: list[float]) -> list[list[float]]:
    rows: list[list[float]] = []
    seen: set[tuple[float, ...]] = set()
    for base, relief in product(base_thresholds, reliefs):
        # Relax long/very-long predictions while keeping short/medium stricter.
        values = [
            float(base),
            float(base),
            max(min(base_thresholds), float(base) - float(relief) / 2.0),
            max(min(base_thresholds), float(base) - float(relief)),
        ]
        key = tuple(round(value, 6) for value in values)
        if key not in seen:
            rows.append(values)
            seen.add(key)
    return rows


def calibrate_run(
    checkpoint_dir: pathlib.Path,
    run_path: pathlib.Path,
    thresholds: list[float],
    reliefs: list[float],
    max_background_fpr: float,
    batch_size: int,
    event_aux_score_mode_override: str | None = None,
    event_aux_gate_threshold_override: float | None = None,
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
    )
    test = collect_predictions(
        run,
        checkpoint,
        min_score=min_score,
        batch_size=batch_size,
        split="test",
        event_aux_score_mode_override=event_aux_score_mode_override,
        event_aux_gate_threshold_override=event_aux_gate_threshold_override,
    )
    edges = _duration_edges(val)
    val_rows = []
    for values in _candidate_thresholds(thresholds, reliefs):
        row = metrics_at_duration_thresholds(val, values, edges)
        row["base_threshold"] = float(values[0])
        val_rows.append(row)
    feasible = [
        row for row in val_rows
        if row["background_fpr"] is not None and row["background_fpr"] <= max_background_fpr
    ]
    if feasible:
        feasible.sort(
            key=lambda row: (
                row["event_recall@0.5"],
                row["event_AP@0.5"],
                row["known_mAP@0.5"],
                -sum(row["thresholds"]),
            ),
            reverse=True,
        )
        chosen_val = feasible[0]
        status = "fpr_constrained"
    else:
        val_rows.sort(
            key=lambda row: (
                row["background_fpr"] if row["background_fpr"] is not None else 1.0,
                -row["event_recall@0.5"],
            )
        )
        chosen_val = val_rows[0]
        status = "no_feasible_threshold"
    test_row = metrics_at_duration_thresholds(test, chosen_val["thresholds"], edges)
    return {
        "run_tag": run["run_tag"],
        "channels": run.get("channels"),
        "event_aux_score_mode": event_aux_score_mode_override or run.get("event_aux_score_mode", "none"),
        "event_aux_gate_threshold": (
            float(event_aux_gate_threshold_override)
            if event_aux_gate_threshold_override is not None
            else float(run.get("event_aux_gate_threshold", 0.5))
        ),
        "max_background_fpr": max_background_fpr,
        "selection_status": status,
        "chosen_threshold": min(float(value) for value in chosen_val["thresholds"]),
        "chosen_thresholds": chosen_val["thresholds"],
        "duration_edges": edges,
        "val_at_threshold": chosen_val,
        "test_at_threshold": test_row,
        "val_sweep": val_rows,
    }


def _write_csv(path: pathlib.Path, reports: list[dict]) -> None:
    fields = [
        "run_tag",
        "selection_status",
        "event_aux_score_mode",
        "event_aux_gate_threshold",
        "threshold_short",
        "threshold_medium",
        "threshold_long",
        "threshold_very_long",
        "val_event_recall@0.5",
        "val_background_fpr",
        "test_known_mAP@0.5",
        "test_event_recall@0.5",
        "test_background_fpr",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for report in reports:
            val = report["val_at_threshold"]
            test = report["test_at_threshold"]
            thresholds = report["chosen_thresholds"]
            writer.writerow(
                {
                    "run_tag": report["run_tag"],
                    "selection_status": report["selection_status"],
                    "event_aux_score_mode": report["event_aux_score_mode"],
                    "event_aux_gate_threshold": report["event_aux_gate_threshold"],
                    "threshold_short": thresholds[0],
                    "threshold_medium": thresholds[1],
                    "threshold_long": thresholds[2],
                    "threshold_very_long": thresholds[3],
                    "val_event_recall@0.5": val["event_recall@0.5"],
                    "val_background_fpr": val["background_fpr"],
                    "test_known_mAP@0.5": test["known_mAP@0.5"],
                    "test_event_recall@0.5": test["event_recall@0.5"],
                    "test_background_fpr": test["background_fpr"],
                }
            )


def _write_markdown(path: pathlib.Path, reports: list[dict]) -> None:
    lines = [
        "# P2 Duration-Calibrated Thresholds",
        "",
        "Thresholds are selected on validation by predicted duration bin, then reported on test.",
        "",
        "| Run | Status | short | medium | long | very-long | Test mAP@0.5 | Test Recall | Test FPR |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for report in reports:
        thresholds = report["chosen_thresholds"]
        test = report["test_at_threshold"]
        lines.append(
            "| "
            + " | ".join(
                [
                    report["run_tag"],
                    report["selection_status"],
                    *[f"{value:.2f}" for value in thresholds],
                    f"{test['known_mAP@0.5']:.3f}",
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
    parser.add_argument("--runs-dir", default=None)
    parser.add_argument("--checkpoint-dir", default=None)
    parser.add_argument("--run-tag-regex", default=None)
    parser.add_argument("--thresholds", default="0.30,0.34,0.38,0.42,0.46,0.50,0.54,0.58,0.60")
    parser.add_argument("--long-reliefs", default="0.00,0.04,0.08,0.12")
    parser.add_argument("--max-background-fpr", type=float, default=0.05)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--event-aux-score-mode-override", choices=["none", "product", "sqrt_product", "gate"], default=None)
    parser.add_argument("--event-aux-gate-threshold-override", type=float, default=None)
    parser.add_argument("--output-suffix", default="")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = pathlib.Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    runs_dir = pathlib.Path(args.runs_dir) if args.runs_dir else output_dir / "runs"
    checkpoint_dir = pathlib.Path(args.checkpoint_dir) if args.checkpoint_dir else output_dir
    thresholds = [float(item) for item in args.thresholds.split(",") if item.strip()]
    reliefs = [float(item) for item in args.long_reliefs.split(",") if item.strip()]
    pattern = re.compile(args.run_tag_regex) if args.run_tag_regex else None
    run_paths = []
    for path in sorted(runs_dir.glob("*.json")):
        if pattern is None:
            run_paths.append(path)
            continue
        run = json.loads(path.read_text(encoding="utf-8"))
        if pattern.search(str(run.get("run_tag", ""))):
            run_paths.append(path)
    reports = [
        calibrate_run(
            checkpoint_dir,
            path,
            thresholds,
            reliefs,
            args.max_background_fpr,
            args.batch_size,
            event_aux_score_mode_override=args.event_aux_score_mode_override,
            event_aux_gate_threshold_override=args.event_aux_gate_threshold_override,
        )
        for path in run_paths
    ]
    suffix = str(args.output_suffix)
    (output_dir / f"duration_calibrated_thresholds{suffix}.json").write_text(
        json.dumps(reports, indent=2),
        encoding="utf-8",
    )
    (output_dir / f"calibrated_thresholds{suffix}.json").write_text(
        json.dumps(reports, indent=2),
        encoding="utf-8",
    )
    _write_csv(output_dir / f"duration_calibrated_thresholds{suffix}.csv", reports)
    _write_markdown(output_dir / f"duration_calibrated_thresholds{suffix}.md", reports)
    print(json.dumps({"status": "ok", "runs": len(reports)}, indent=2))


if __name__ == "__main__":
    main()
