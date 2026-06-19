#!/usr/bin/env python3
"""Analyze calibrated P2 detection errors for one checkpoint."""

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
)
from detseg.metrics import compute_map1d, compute_prf_at_threshold  # noqa: E402


CLASS_NAMES = ["2um", "4um", "10um"]


def _iou(left_a: float, right_a: float, left_b: float, right_b: float) -> float:
    inter = max(0.0, min(right_a, right_b) - max(left_a, left_b))
    union = max(right_a, right_b) - min(left_a, left_b)
    return inter / union if union > 0 else 0.0


def _load_run(output_dir: pathlib.Path, run_tag: str | None) -> tuple[pathlib.Path, dict]:
    run_paths = sorted((output_dir / "runs").glob("*.json"))
    if run_tag is None:
        cal_path = output_dir / "calibrated_thresholds.json"
        if not cal_path.is_file():
            raise FileNotFoundError(f"missing calibrated thresholds: {cal_path}")
        reports = json.loads(cal_path.read_text(encoding="utf-8"))
        if not reports:
            raise RuntimeError(f"no reports in {cal_path}")
        run_tag = str(reports[0]["run_tag"])
    for path in run_paths:
        run = json.loads(path.read_text(encoding="utf-8"))
        if run["run_tag"] == run_tag:
            return path, run
    raise FileNotFoundError(f"run_tag not found in {output_dir / 'runs'}: {run_tag}")


def _load_threshold(output_dir: pathlib.Path, run_tag: str, threshold: float | None) -> float:
    if threshold is not None:
        return float(threshold)
    cal_path = output_dir / "calibrated_thresholds.json"
    reports = json.loads(cal_path.read_text(encoding="utf-8"))
    for report in reports:
        if report["run_tag"] == run_tag:
            return float(report["chosen_threshold"])
    raise FileNotFoundError(f"no calibrated threshold for {run_tag} in {cal_path}")


def _empty_class_counts() -> list[dict]:
    return [
        {
            "class_name": name,
            "matched": 0,
            "class_confusion": 0,
            "localization_miss": 0,
            "no_overlap_miss": 0,
        }
        for name in CLASS_NAMES
    ]


def _gt_error_breakdown(preds: list[list[tuple]], known_gts: list[list[tuple]]) -> list[dict]:
    counts = _empty_class_counts()
    for sample_preds, sample_gts in zip(preds, known_gts):
        for cid, gt_left, gt_right in sample_gts:
            cid = int(cid)
            best = None
            for pred in sample_preds:
                pred_cid, score, pred_left, pred_right = pred
                iou = _iou(gt_left, gt_right, float(pred_left), float(pred_right))
                candidate = (iou, int(pred_cid), float(score))
                if best is None or candidate > best:
                    best = candidate
            if best is None or best[0] < 0.1:
                counts[cid]["no_overlap_miss"] += 1
            elif best[0] < 0.5:
                counts[cid]["localization_miss"] += 1
            elif best[1] != cid:
                counts[cid]["class_confusion"] += 1
            else:
                counts[cid]["matched"] += 1
    return counts


def analyze(
    output_dir: pathlib.Path,
    run_tag: str | None,
    threshold: float | None,
    batch_size: int,
    event_aux_score_mode_override: str | None,
) -> dict:
    run_path, run = _load_run(output_dir, run_tag)
    chosen_threshold = _load_threshold(output_dir, run["run_tag"], threshold)
    checkpoint = output_dir / f"{run['run_tag']}_best.pth"
    collected = collect_predictions(
        run,
        checkpoint,
        min_score=min(chosen_threshold, 0.01),
        batch_size=batch_size,
        split="test",
        event_aux_score_mode_override=event_aux_score_mode_override,
    )
    preds = filter_preds(collected["preds"], chosen_threshold)
    known_map = compute_map1d(
        preds,
        collected["known_gts"],
        num_classes=len(CLASS_NAMES),
        iou_thresholds=(0.5,),
    )
    prf = compute_prf_at_threshold(
        preds,
        collected["known_gts"],
        num_classes=len(CLASS_NAMES),
        score_thresh=0.0,
        iou_thresh=0.5,
    )
    event_preds = class_agnostic_preds(preds)
    background_samples = len(collected["background_scores"])
    background_fp = sum(score >= chosen_threshold for score in collected["background_scores"])
    return {
        "run_tag": run["run_tag"],
        "run_path": str(run_path),
        "threshold": chosen_threshold,
        "event_aux_score_mode": event_aux_score_mode_override or run.get("event_aux_score_mode", "none"),
        "known_mAP@0.5": float(known_map["mAP@0.5"]),
        "per_class_AP@0.5": {
            name: float(ap) for name, ap in zip(CLASS_NAMES, known_map["per_class_AP@0.5"])
        },
        "per_class_prf@0.5": {
            name: prf["per_class"][idx] for idx, name in enumerate(CLASS_NAMES)
        },
        "micro_prf@0.5": prf["micro"],
        "macro_prf@0.5": prf["macro"],
        "event_recall@0.5": event_recall_at_iou(event_preds, collected["event_gts"]),
        "event_gt_count": sum(len(rows) for rows in collected["event_gts"]),
        "background_samples": background_samples,
        "background_fp_samples": background_fp,
        "background_fpr": background_fp / background_samples if background_samples else None,
        "gt_error_breakdown": _gt_error_breakdown(preds, collected["known_gts"]),
    }


def _write_markdown(path: pathlib.Path, report: dict) -> None:
    lines = [
        "# P2 Calibrated Error Analysis",
        "",
        f"Run: `{report['run_tag']}`",
        f"Threshold: `{report['threshold']:.3f}`",
        f"Event aux score mode: `{report['event_aux_score_mode']}`",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Known mAP@0.5 | {report['known_mAP@0.5']:.3f} |",
        f"| Event recall@0.5 | {report['event_recall@0.5']:.3f} |",
        f"| Background FPR | {report['background_fpr']:.3f} |",
        "",
        "## Per Class",
        "",
        "| Class | AP@0.5 | Precision | Recall | F1 | TP | FP | FN |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, prf in report["per_class_prf@0.5"].items():
        lines.append(
            "| "
            + " | ".join(
                [
                    name,
                    f"{report['per_class_AP@0.5'][name]:.3f}",
                    f"{prf['precision']:.3f}",
                    f"{prf['recall']:.3f}",
                    f"{prf['f1']:.3f}",
                    str(prf["tp"]),
                    str(prf["fp"]),
                    str(prf["fn"]),
                ]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "## GT Error Breakdown",
            "",
            "| Class | Matched | Class confusion | Localization miss | No-overlap miss |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for row in report["gt_error_breakdown"]:
        lines.append(
            "| "
            + " | ".join(
                [
                    row["class_name"],
                    str(row["matched"]),
                    str(row["class_confusion"]),
                    str(row["localization_miss"]),
                    str(row["no_overlap_miss"]),
                ]
            )
            + " |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--run-tag", default=None)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--event-aux-score-mode-override",
        choices=["none", "product", "sqrt_product", "gate"],
        default=None,
    )
    parser.add_argument("--output-prefix", default="calibrated_error_analysis")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = pathlib.Path(args.output_dir)
    report = analyze(
        output_dir=output_dir,
        run_tag=args.run_tag,
        threshold=args.threshold,
        batch_size=args.batch_size,
        event_aux_score_mode_override=args.event_aux_score_mode_override,
    )
    json_path = output_dir / f"{args.output_prefix}.json"
    md_path = output_dir / f"{args.output_prefix}.md"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    _write_markdown(md_path, report)
    print(json.dumps({"status": "ok", "run_tag": report["run_tag"]}, indent=2))


if __name__ == "__main__":
    main()
