#!/usr/bin/env python3
"""Choose per-class P2 score thresholds on validation and report test metrics."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import pathlib
from P2.p2.bootstrap import ensure_p1_on_path

ensure_p1_on_path()

from P2.p2.thresholding import (  # noqa: E402
    class_agnostic_preds,
    collect_predictions,
    event_recall_at_iou,
)
from detseg.metrics import compute_map1d, compute_prf_at_threshold  # noqa: E402


CLASS_NAMES = ["2um", "4um", "10um"]


def _filter_preds_per_class(preds: list[list[tuple]], thresholds: list[float]) -> list[list[tuple]]:
    out = []
    for sample in preds:
        rows = []
        for cid, score, left, right in sample:
            cid = int(cid)
            if 0 <= cid < len(thresholds) and float(score) >= float(thresholds[cid]):
                rows.append((cid, float(score), float(left), float(right)))
        out.append(rows)
    return out


def _background_fpr_per_class(collected: dict, thresholds: list[float]) -> tuple[float | None, int, int]:
    bg_scores_by_class = collected.get("background_scores_by_class") or []
    if not bg_scores_by_class:
        return None, 0, 0
    fp = 0
    for scores in bg_scores_by_class:
        if any(float(score) >= float(thresholds[cid]) for cid, score in enumerate(scores)):
            fp += 1
    return fp / len(bg_scores_by_class), fp, len(bg_scores_by_class)


def _metrics_at(collected: dict, thresholds: list[float]) -> dict:
    preds = _filter_preds_per_class(collected["preds"], thresholds)
    known_map = compute_map1d(
        preds,
        collected["known_gts"],
        num_classes=len(CLASS_NAMES),
        iou_thresholds=(0.5,),
    )
    event_preds = class_agnostic_preds(preds)
    event_map = compute_map1d(
        event_preds,
        collected["event_gts"],
        num_classes=1,
        iou_thresholds=(0.5,),
    )
    prf = compute_prf_at_threshold(
        preds,
        collected["known_gts"],
        num_classes=len(CLASS_NAMES),
        score_thresh=0.0,
        iou_thresh=0.5,
    )
    bg_fpr, bg_fp, bg_n = _background_fpr_per_class(collected, thresholds)
    return {
        "thresholds": {name: float(thresholds[idx]) for idx, name in enumerate(CLASS_NAMES)},
        "known_mAP@0.5": float(known_map["mAP@0.5"]),
        "per_class_AP@0.5": {
            name: float(known_map["per_class_AP@0.5"][idx])
            for idx, name in enumerate(CLASS_NAMES)
        },
        "per_class_recall@0.5": {
            name: float(prf["per_class"][idx]["recall"])
            for idx, name in enumerate(CLASS_NAMES)
        },
        "per_class_precision@0.5": {
            name: float(prf["per_class"][idx]["precision"])
            for idx, name in enumerate(CLASS_NAMES)
        },
        "macro_f1@0.5": float(prf["macro"]["f1"]),
        "event_AP@0.5": float(event_map["mAP@0.5"]),
        "event_recall@0.5": event_recall_at_iou(event_preds, collected["event_gts"]),
        "background_samples": bg_n,
        "background_fp_samples": bg_fp,
        "background_fpr": bg_fpr,
    }


def _choose_thresholds(collected: dict, threshold_grid: list[float], max_background_fpr: float) -> tuple[list[float], dict, str]:
    feasible = []
    fallback = []
    for thresholds in itertools.product(threshold_grid, repeat=len(CLASS_NAMES)):
        bg_fpr, _bg_fp, _bg_n = _background_fpr_per_class(collected, list(thresholds))
        if bg_fpr is None:
            continue
        if bg_fpr <= max_background_fpr:
            metrics = _metrics_at(collected, list(thresholds))
            feasible.append(metrics)
        else:
            fallback.append((bg_fpr, list(thresholds)))
    if feasible:
        feasible.sort(
            key=lambda row: (
                row["known_mAP@0.5"],
                row["macro_f1@0.5"],
                row["event_recall@0.5"],
            ),
            reverse=True,
        )
        best = feasible[0]
        return [best["thresholds"][name] for name in CLASS_NAMES], best, "fpr_constrained"
    fallback.sort(key=lambda row: row[0])
    thresholds = fallback[0][1] if fallback else [max(threshold_grid)] * len(CLASS_NAMES)
    return thresholds, _metrics_at(collected, thresholds), "no_feasible_threshold"


def _load_runs(output_dir: pathlib.Path, run_tags: set[str] | None) -> list[pathlib.Path]:
    paths = []
    for path in sorted((output_dir / "runs").glob("*.json")):
        run = json.loads(path.read_text(encoding="utf-8"))
        if run_tags is None or run["run_tag"] in run_tags:
            paths.append(path)
    if not paths:
        raise FileNotFoundError("no matching run JSON files")
    return paths


def calibrate_run(
    output_dir: pathlib.Path,
    run_path: pathlib.Path,
    threshold_grid: list[float],
    max_background_fpr: float,
    batch_size: int,
) -> dict:
    run = json.loads(run_path.read_text(encoding="utf-8"))
    checkpoint = output_dir / f"{run['run_tag']}_best.pth"
    min_score = min(threshold_grid)
    val = collect_predictions(run, checkpoint, min_score=min_score, batch_size=batch_size, split="val")
    test = collect_predictions(run, checkpoint, min_score=min_score, batch_size=batch_size, split="test")
    thresholds, val_metrics, status = _choose_thresholds(val, threshold_grid, max_background_fpr)
    test_metrics = _metrics_at(test, thresholds)
    return {
        "run_tag": run["run_tag"],
        "selection_status": status,
        "max_background_fpr": max_background_fpr,
        "threshold_grid": threshold_grid,
        "chosen_thresholds": {name: float(thresholds[idx]) for idx, name in enumerate(CLASS_NAMES)},
        "val_at_thresholds": val_metrics,
        "test_at_thresholds": test_metrics,
    }


def _write_csv(path: pathlib.Path, reports: list[dict]) -> None:
    fields = [
        "run_tag",
        "selection_status",
        "thr_2um",
        "thr_4um",
        "thr_10um",
        "test_known_mAP@0.5",
        "test_event_AP@0.5",
        "test_event_recall@0.5",
        "test_background_fpr",
        "test_AP_2um",
        "test_AP_4um",
        "test_AP_10um",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for report in reports:
            test = report["test_at_thresholds"]
            thresholds = report["chosen_thresholds"]
            writer.writerow(
                {
                    "run_tag": report["run_tag"],
                    "selection_status": report["selection_status"],
                    "thr_2um": thresholds["2um"],
                    "thr_4um": thresholds["4um"],
                    "thr_10um": thresholds["10um"],
                    "test_known_mAP@0.5": test["known_mAP@0.5"],
                    "test_event_AP@0.5": test["event_AP@0.5"],
                    "test_event_recall@0.5": test["event_recall@0.5"],
                    "test_background_fpr": test["background_fpr"],
                    "test_AP_2um": test["per_class_AP@0.5"]["2um"],
                    "test_AP_4um": test["per_class_AP@0.5"]["4um"],
                    "test_AP_10um": test["per_class_AP@0.5"]["10um"],
                }
            )


def _write_markdown(path: pathlib.Path, reports: list[dict]) -> None:
    lines = [
        "# P2 Per-Class Calibrated Thresholds",
        "",
        "Thresholds are selected on validation under a global background-FPR constraint, then reported on test.",
        "",
        "| Run | Status | Thr 2um | Thr 4um | Thr 10um | Test mAP@0.5 | Event AP | Event Recall | Test FPR | AP 2um | AP 4um | AP 10um |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for report in reports:
        t = report["chosen_thresholds"]
        test = report["test_at_thresholds"]
        ap = test["per_class_AP@0.5"]
        lines.append(
            "| "
            + " | ".join(
                [
                    report["run_tag"],
                    report["selection_status"],
                    f"{t['2um']:.2f}",
                    f"{t['4um']:.2f}",
                    f"{t['10um']:.2f}",
                    f"{test['known_mAP@0.5']:.3f}",
                    f"{test['event_AP@0.5']:.3f}",
                    f"{test['event_recall@0.5']:.3f}",
                    "-" if test["background_fpr"] is None else f"{test['background_fpr']:.3f}",
                    f"{ap['2um']:.3f}",
                    f"{ap['4um']:.3f}",
                    f"{ap['10um']:.3f}",
                ]
            )
            + " |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--thresholds", default="0.30,0.34,0.38,0.42,0.46,0.50,0.54,0.58,0.62")
    parser.add_argument("--max-background-fpr", type=float, default=0.05)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--run-tags", default=None, help="Comma-separated run tags. Defaults to all runs.")
    parser.add_argument("--output-prefix", default="per_class_calibrated_thresholds")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = pathlib.Path(args.output_dir)
    run_tags = {item.strip() for item in args.run_tags.split(",")} if args.run_tags else None
    threshold_grid = [float(item) for item in args.thresholds.split(",") if item.strip()]
    reports = [
        calibrate_run(output_dir, path, threshold_grid, args.max_background_fpr, args.batch_size)
        for path in _load_runs(output_dir, run_tags)
    ]
    (output_dir / f"{args.output_prefix}.json").write_text(
        json.dumps(reports, indent=2),
        encoding="utf-8",
    )
    _write_csv(output_dir / f"{args.output_prefix}.csv", reports)
    _write_markdown(output_dir / f"{args.output_prefix}.md", reports)
    print(json.dumps({"status": "ok", "runs": len(reports)}, indent=2))


if __name__ == "__main__":
    main()
