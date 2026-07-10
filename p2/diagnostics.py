"""Diagnostic bundles for trained P2 detection runs."""

from __future__ import annotations

import csv
import json
import math
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

import numpy as np

from P2.p2.bootstrap import ensure_p1_on_path

ensure_p1_on_path()

from detseg.metrics import compute_map1d
from detseg.metrics.collar_f1 import report_collar_f1_tight_loose
from detseg.metrics.pr_curves import compute_confusion_at_threshold, compute_pr_curves_per_class
from detseg.metrics.scale_analysis import collect_scale_metrics
from detseg.metrics.tide import compute_tide

from P2.p2.calibration import metrics_at, metrics_at_duration_thresholds
from P2.p2.thresholding import (
    class_agnostic_preds,
    filter_preds,
    filter_preds_by_duration,
    filter_preds_per_class,
)


CLASS_NAMES = ("2um", "4um", "10um")


def json_safe(value: Any) -> Any:
    """Convert numpy values and non-finite floats to strict JSON values."""
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if is_dataclass(value) and not isinstance(value, type):
        return json_safe(asdict(value))
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return value


def choose_run_threshold(
    run: dict,
    run_tag: str,
    threshold_source: str,
    calibrated_reports: list[dict] | None = None,
) -> tuple[float, str]:
    """Resolve the operating threshold for diagnostics."""
    if threshold_source == "run":
        return float(run.get("score_thresh", 0.3)), "run_score_thresh"
    if threshold_source != "calibrated":
        raise ValueError(f"unsupported threshold source: {threshold_source}")
    for report in calibrated_reports or []:
        if str(report.get("run_tag")) == run_tag:
            return float(report["chosen_threshold"]), "calibrated"
    return float(run.get("score_thresh", 0.3)), "run_score_thresh"


def choose_run_thresholds(
    run: dict,
    run_tag: str,
    threshold_source: str,
    calibrated_reports: list[dict] | None = None,
) -> tuple[list[float], str]:
    """Resolve per-class operating thresholds for diagnostics."""
    if threshold_source == "run":
        value = float(run.get("score_thresh", 0.3))
        return [value, value, value], "run_score_thresh"
    if threshold_source != "calibrated":
        raise ValueError(f"unsupported threshold source: {threshold_source}")
    for report in calibrated_reports or []:
        if str(report.get("run_tag")) == run_tag:
            thresholds = report.get("chosen_thresholds") or {}
            return [float(thresholds[name]) for name in CLASS_NAMES], "per_class_calibrated"
    value = float(run.get("score_thresh", 0.3))
    return [value, value, value], "run_score_thresh"


def choose_run_duration_thresholds(
    run: dict,
    run_tag: str,
    threshold_source: str,
    calibrated_reports: list[dict] | None = None,
) -> tuple[list[float], list[float], str]:
    """Resolve duration-bin operating thresholds for diagnostics."""
    if threshold_source == "run":
        value = float(run.get("score_thresh", 0.3))
        return [value, value, value, value], [1000.0, 1500.0, 2000.0], "run_score_thresh"
    if threshold_source != "calibrated":
        raise ValueError(f"unsupported threshold source: {threshold_source}")
    for report in calibrated_reports or []:
        if str(report.get("run_tag")) == run_tag:
            return (
                [float(value) for value in report["chosen_thresholds"]],
                [float(value) for value in report["duration_edges"]],
                "duration_calibrated",
            )
    value = float(run.get("score_thresh", 0.3))
    return [value, value, value, value], [1000.0, 1500.0, 2000.0], "run_score_thresh"


def _background_fpr_per_class(collected: dict, thresholds: list[float]) -> float | None:
    scores_by_class = collected.get("background_scores_by_class") or []
    if not scores_by_class:
        return None
    fp = 0
    for scores in scores_by_class:
        if any(float(score) >= float(thresholds[cid]) for cid, score in enumerate(scores)):
            fp += 1
    return fp / len(scores_by_class)


def _threshold_metrics_per_class(collected: dict, thresholds: list[float]) -> dict:
    preds = filter_preds_per_class(collected["preds"], thresholds)
    event_preds = class_agnostic_preds(preds)
    known_map = compute_map1d(preds, collected["known_gts"], num_classes=3, iou_thresholds=(0.5,))
    event_map = compute_map1d(event_preds, collected["event_gts"], num_classes=1, iou_thresholds=(0.5,))
    bg_fpr = _background_fpr_per_class(collected, thresholds)
    return {
        "thresholds": {name: float(thresholds[idx]) for idx, name in enumerate(CLASS_NAMES)},
        "known_mAP@0.5": float(known_map["mAP@0.5"]),
        "event_AP@0.5": float(event_map["mAP@0.5"]),
        "event_recall@0.5": _event_recall(event_preds, collected["event_gts"]),
        "background_fpr": bg_fpr,
    }


def _event_recall(preds: list[list[tuple]], gts: list[list[tuple]], iou_thresh: float = 0.5) -> float:
    matched = 0
    total = 0
    for sample_preds, sample_gts in zip(preds, gts):
        used = set()
        total += len(sample_gts)
        for _cid, gt_l, gt_r in sample_gts:
            best_iou = 0.0
            best_idx = None
            for idx, (_pcid, _score, pred_l, pred_r) in enumerate(sample_preds):
                if idx in used:
                    continue
                inter = max(0.0, min(gt_r, pred_r) - max(gt_l, pred_l))
                union = max(gt_r, pred_r) - min(gt_l, pred_l)
                iou = inter / union if union > 0 else 0.0
                if iou > best_iou:
                    best_iou = iou
                    best_idx = idx
            if best_idx is not None and best_iou >= iou_thresh:
                used.add(best_idx)
                matched += 1
    return matched / total if total else 0.0


def dominant_failure(report: dict) -> dict:
    """Pick the most actionable failure label from a diagnostic report."""
    event_tide = report.get("event_tide", {})
    known_tide = report.get("tide", {})
    event_counts = event_tide.get("counts", {})
    known_counts = known_tide.get("counts", {})
    scale = report.get("scale_metrics", {})
    by_duration = ((scale.get("by_duration") or {}).get("bins") or [])

    bg = int(event_counts.get("bg", 0) or 0)
    missed = int(event_counts.get("missed", 0) or 0)
    loc = int(known_counts.get("loc", 0) or 0)
    cls = int(known_counts.get("cls", 0) or 0)
    dup = int(known_counts.get("dup", 0) or 0)
    candidates = {
        "background_hallucination": bg,
        "missed_events": missed,
        "localization_error": loc,
        "class_confusion": cls,
        "duplicate_detections": dup,
    }

    worst_duration = None
    finite_bins = [
        row for row in by_duration
        if row.get("n_gt", 0) and row.get("mAP@0.5") is not None
    ]
    if finite_bins:
        worst_duration = min(finite_bins, key=lambda row: float(row.get("mAP@0.5", 0.0)))
        if float(worst_duration.get("mAP@0.5", 0.0)) < 0.25:
            candidates["duration_scale_weakness"] = int(worst_duration.get("n_gt", 0))

    label, value = max(candidates.items(), key=lambda item: item[1])
    if value <= 0:
        label = "no_dominant_failure"
    return {
        "label": label,
        "evidence": {
            "count": int(value),
            "event_tide_counts": event_counts,
            "known_tide_counts": known_counts,
            "worst_duration_bin": worst_duration,
        },
    }


def build_diagnostic_report(
    *,
    run: dict,
    run_tag: str,
    split: str,
    collected: dict,
    threshold: float,
    threshold_source: str,
    per_class_thresholds: list[float] | None = None,
    duration_thresholds: list[float] | None = None,
    duration_edges: list[float] | None = None,
) -> dict:
    """Compute the full P2 diagnostic bundle from collected predictions."""
    if per_class_thresholds is not None:
        preds = filter_preds_per_class(collected["preds"], per_class_thresholds)
    elif duration_thresholds is not None and duration_edges is not None:
        preds = filter_preds_by_duration(collected["preds"], duration_thresholds, duration_edges)
    else:
        preds = filter_preds(collected["preds"], threshold)
    event_preds = class_agnostic_preds(preds)
    known_gts = collected["known_gts"]
    event_gts = collected["event_gts"]
    known_map = compute_map1d(preds, known_gts, num_classes=3, iou_thresholds=(0.3, 0.5, 0.7))
    event_map = compute_map1d(event_preds, event_gts, num_classes=1, iou_thresholds=(0.5,))
    if per_class_thresholds is not None:
        threshold_metrics = _threshold_metrics_per_class(collected, per_class_thresholds)
    elif duration_thresholds is not None and duration_edges is not None:
        threshold_metrics = metrics_at_duration_thresholds(collected, duration_thresholds, duration_edges)
    else:
        threshold_metrics = metrics_at(collected, threshold)
    confusion = compute_confusion_at_threshold(
        preds,
        known_gts,
        num_classes=3,
        score_thresh=threshold,
        iou_thresh=0.5,
    )
    pr_curves = compute_pr_curves_per_class(preds, known_gts, num_classes=3, iou_thresh=0.5)
    scale_metrics = collect_scale_metrics(preds, known_gts, num_classes=3, iou_thresholds=(0.3, 0.5, 0.7))
    tide = compute_tide(preds, known_gts, num_classes=3, main_iou=0.5, bg_iou=0.1)
    event_tide = compute_tide(event_preds, event_gts, num_classes=1, main_iou=0.5, bg_iou=0.1)
    collar_f1 = report_collar_f1_tight_loose(
        preds,
        known_gts,
        num_classes=3,
        tight_collar=5.0,
        loose_collar=50.0,
        score_thresh=threshold,
    )
    report = {
        "run_tag": run_tag,
        "dataset": run.get("dataset"),
        "split": split,
        "threshold": float(threshold),
        "threshold_source": threshold_source,
        "per_class_thresholds": (
            {name: float(per_class_thresholds[idx]) for idx, name in enumerate(CLASS_NAMES)}
            if per_class_thresholds is not None
            else None
        ),
        "duration_thresholds": (
            {
                label: float(duration_thresholds[idx])
                for idx, label in enumerate(("short", "medium", "long", "very_long"))
            }
            if duration_thresholds is not None
            else None
        ),
        "duration_edges": [float(value) for value in duration_edges] if duration_edges is not None else None,
        "channels": collected.get("channels"),
        "known_map": known_map,
        "event_map": event_map,
        "background_fpr": threshold_metrics.get("background_fpr"),
        "threshold_metrics": threshold_metrics,
        "tide": tide,
        "event_tide": event_tide,
        "collar_f1": collar_f1,
        "confusion": confusion,
        "pr_curves": pr_curves,
        "scale_metrics": scale_metrics,
    }
    report["dominant_failure"] = dominant_failure(report)
    return json_safe(report)


def write_diagnostic_artifacts(report: dict, output_dir: Path) -> dict[str, str]:
    """Write JSON, Markdown, and CSV tables for one diagnostic report."""
    diagnostics_dir = output_dir / "diagnostics"
    diagnostics_dir.mkdir(parents=True, exist_ok=True)
    stem = f"diagnostics_{report['run_tag']}_{report['split']}"
    json_path = diagnostics_dir / f"{stem}.json"
    md_path = diagnostics_dir / f"{stem}.md"
    confusion_path = diagnostics_dir / f"{stem}_confusion.csv"
    tide_path = diagnostics_dir / f"{stem}_tide.csv"
    scale_path = diagnostics_dir / f"{stem}_scale.csv"

    json_path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    _write_markdown(md_path, report)
    _write_confusion_csv(confusion_path, report)
    _write_tide_csv(tide_path, report)
    _write_scale_csv(scale_path, report)
    return {
        "json": str(json_path),
        "markdown": str(md_path),
        "confusion_csv": str(confusion_path),
        "tide_csv": str(tide_path),
        "scale_csv": str(scale_path),
    }


def _write_markdown(path: Path, report: dict) -> None:
    tm = report["threshold_metrics"]
    dom = report["dominant_failure"]
    lines = [
        f"# P2 Diagnostics - {report['run_tag']} ({report['split']})",
        "",
        f"- threshold: {report['threshold']:.3f} ({report['threshold_source']})",
        f"- known_mAP@0.5: {_fmt(tm.get('known_mAP@0.5'))}",
        f"- event_AP@0.5: {_fmt(tm.get('event_AP@0.5'))}",
        f"- event_recall@0.5: {_fmt(tm.get('event_recall@0.5'))}",
        f"- background_fpr: {_fmt(tm.get('background_fpr'))}",
        f"- dominant_failure: {dom['label']}",
        "",
        "## TIDE Counts",
        "",
        "| Type | Known | Event |",
        "|---|---:|---:|",
    ]
    if report.get("per_class_thresholds"):
        values = report["per_class_thresholds"]
        lines.insert(
            4,
            "- per_class_thresholds: "
            + ", ".join(f"{name}={float(values[name]):.3f}" for name in CLASS_NAMES),
        )
    if report.get("duration_thresholds"):
        values = report["duration_thresholds"]
        lines.insert(
            4,
            "- duration_thresholds: "
            + ", ".join(f"{name}={float(values[name]):.3f}" for name in ("short", "medium", "long", "very_long")),
        )
    known_counts = report.get("tide", {}).get("counts", {})
    event_counts = report.get("event_tide", {}).get("counts", {})
    for key in ("TP", "cls", "loc", "dup", "bg", "missed"):
        lines.append(f"| {key} | {known_counts.get(key, 0)} | {event_counts.get(key, 0)} |")
    lines.extend(["", "## Duration AP", "", "| Bin | n_gt | mAP@0.5 |", "|---|---:|---:|"])
    for row in ((report.get("scale_metrics", {}).get("by_duration") or {}).get("bins") or []):
        lines.append(f"| {row.get('label')} | {row.get('n_gt')} | {_fmt(row.get('mAP@0.5'))} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_confusion_csv(path: Path, report: dict) -> None:
    labels = [*CLASS_NAMES, "background_or_missed"]
    matrix = report["confusion"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["gt_pred", *labels])
        for label, row in zip(labels, matrix):
            writer.writerow([label, *row])


def _write_tide_csv(path: Path, report: dict) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["metric", "type", "count"])
        writer.writeheader()
        for metric_name in ("tide", "event_tide"):
            for key, value in (report.get(metric_name, {}).get("counts") or {}).items():
                writer.writerow({"metric": metric_name, "type": key, "count": value})


def _write_scale_csv(path: Path, report: dict) -> None:
    fields = ["group", "label", "n_samples", "n_gt", "mAP@0.3", "mAP@0.5", "mAP@0.7"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        scale = report.get("scale_metrics", {})
        for group, rows in (
            ("duration", (scale.get("by_duration") or {}).get("bins") or []),
            ("density", (scale.get("by_density") or {}).get("bins") or []),
        ):
            for row in rows:
                writer.writerow({field: row.get(field) for field in fields} | {"group": group})


def _fmt(value: Any) -> str:
    if value is None:
        return "-"
    return f"{float(value):.3f}"
