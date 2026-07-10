"""Global threshold calibration helpers for P2 detectors."""

from __future__ import annotations

from P2.p2.bootstrap import ensure_p1_on_path

ensure_p1_on_path()

from detseg.metrics import compute_map1d
from P2.p2.thresholding import (
    class_agnostic_preds,
    event_recall_at_iou,
    filter_preds,
    filter_preds_by_duration,
)

def _metrics_at(collected: dict, threshold: float) -> dict:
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
    n_bg = len(collected["background_scores"])
    bg_fp = sum(score >= threshold for score in collected["background_scores"])
    return {
        "threshold": threshold,
        "known_mAP@0.5": float(known_map["mAP@0.5"]),
        "event_AP@0.5": float(event_map["mAP@0.5"]),
        "event_recall@0.5": event_recall_at_iou(event_preds, collected["event_gts"]),
        "background_samples": n_bg,
        "background_fp_samples": bg_fp,
        "background_fpr": bg_fp / n_bg if n_bg else None,
    }


def _metrics_at_duration_thresholds(collected: dict, thresholds: list[float], edges: list[float]) -> dict:
    preds = filter_preds_by_duration(collected["preds"], thresholds, edges)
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
    bg_flags = collected.get("background_sample_flags") or []
    n_bg = sum(1 for flag in bg_flags if flag)
    bg_fp = 0
    for sample, is_background in zip(collected["preds"], bg_flags):
        if not is_background:
            continue
        kept = filter_preds_by_duration([sample], thresholds, edges)[0]
        if kept:
            bg_fp += 1
    return {
        "thresholds": [float(value) for value in thresholds],
        "duration_edges": [float(value) for value in edges],
        "known_mAP@0.5": float(known_map["mAP@0.5"]),
        "event_AP@0.5": float(event_map["mAP@0.5"]),
        "event_recall@0.5": event_recall_at_iou(event_preds, collected["event_gts"]),
        "background_samples": n_bg,
        "background_fp_samples": bg_fp,
        "background_fpr": bg_fp / n_bg if n_bg else None,
    }


def _choose_threshold(rows: list[dict], max_background_fpr: float) -> tuple[dict, str]:
    feasible = [
        row for row in rows
        if row["background_fpr"] is not None and row["background_fpr"] <= max_background_fpr
    ]
    if feasible:
        feasible.sort(
            key=lambda row: (
                row["event_recall@0.5"],
                row["event_AP@0.5"],
                row["known_mAP@0.5"],
            ),
            reverse=True,
        )
        return feasible[0], "fpr_constrained"
    rows = list(rows)
    rows.sort(
        key=lambda row: (
            row["background_fpr"] if row["background_fpr"] is not None else 1.0,
            -row["event_recall@0.5"],
        )
    )
    return rows[0], "no_feasible_threshold"

# Public helper aliases. Keep underscore names as backward-compatible internals.
metrics_at = _metrics_at
metrics_at_duration_thresholds = _metrics_at_duration_thresholds
choose_threshold = _choose_threshold
