"""Threshold sweep helpers for trained P2 detectors."""

from __future__ import annotations

import json
import pathlib
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader

from P2.p2.bootstrap import ensure_p1_on_path

ensure_p1_on_path()

from detseg.metrics import decode_fcos_predictions
from P2.p2.dataset import P2MultimodalDataset, p2_collate
from P2.p2.modeling import (
    apply_event_aux_score,
    apply_event_class_aux_score,
    build_model,
    select_channels,
)


def _class_agnostic_preds(preds):
    return [
        [(0, float(score), float(left), float(right)) for _cid, score, left, right in sample]
        for sample in preds
    ]


def _event_recall_at_iou(preds, gts, iou_thresh: float = 0.5) -> float:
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


def _collect_predictions(
    run: dict,
    checkpoint_path: pathlib.Path,
    min_score: float,
    batch_size: int,
    split: str = "test",
    event_aux_score_mode_override: str | None = None,
):
    data_root = pathlib.Path(run["dataset"])
    channel_spec = ",".join(run["channels"])
    channel_indices, channel_names = select_channels(data_root, channel_spec)
    test_set = P2MultimodalDataset(data_root, split, channel_indices=channel_indices)
    loader = DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=p2_collate,
    )
    sample_features, _sample_targets, _row = test_set[0]
    args = SimpleNamespace(
        backbone=run.get("backbone", "tcn1d"),
        final_stride=32,
        param_budget=run.get("param_budget"),
        param_budget_tolerance=0.25,
        num_classes=3,
        event_aux_enabled=bool(run.get("event_aux_enabled", False)),
        event_aux_weight=float(run.get("event_aux_weight", 0.0)),
        event_class_aux_enabled=bool(run.get("event_class_aux_enabled", False)),
        event_class_aux_weight=float(run.get("event_class_aux_weight", 0.0)),
        event_ordinal_aux_enabled=bool(run.get("event_ordinal_aux_enabled", False)),
        event_ordinal_aux_weight=float(run.get("event_ordinal_aux_weight", 0.0)),
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _budget_info = build_model(args, int(sample_features.shape[0]), 3, device)
    state = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state)
    model.eval()
    preds_all = []
    known_gts = []
    event_gts = []
    background_scores = []
    background_scores_by_class = []
    background_pred_counts = []
    input_length = int(sample_features.shape[-1])
    event_aux_score_mode = event_aux_score_mode_override or str(run.get("event_aux_score_mode", "none"))
    with torch.no_grad():
        for features, targets, _rows in loader:
            features = features.to(device)
            out = model(features)
            preds = decode_fcos_predictions(
                out,
                strides=tuple(int(s) for s in model.strides),
                input_length=input_length,
                num_classes=3,
                score_thresh=min_score,
            )
            preds = apply_event_aux_score(
                preds,
                out,
                event_aux_score_mode,
                min_score,
            )
            preds = apply_event_class_aux_score(
                preds,
                out,
                str(run.get("event_class_aux_score_mode", "none")),
                min_score,
            )
            preds_all.extend(preds)
            for sample_preds, target in zip(preds, targets):
                known_rows = []
                event_rows = []
                for row in target:
                    cid = int(row[0].item())
                    center = float(row[1].item())
                    width = float(row[2].item())
                    left = (center - width / 2.0) * input_length
                    right = (center + width / 2.0) * input_length
                    event_rows.append((0, left, right))
                    if 0 <= cid < 3:
                        known_rows.append((cid, left, right))
                known_gts.append(known_rows)
                event_gts.append(event_rows)
                if not event_rows:
                    scores = [float(pred[1]) for pred in sample_preds]
                    background_scores.append(max(scores) if scores else 0.0)
                    class_scores = []
                    for cid in range(3):
                        class_values = [float(pred[1]) for pred in sample_preds if int(pred[0]) == cid]
                        class_scores.append(max(class_values) if class_values else 0.0)
                    background_scores_by_class.append(class_scores)
                    background_pred_counts.append(len(scores))
    return {
        "preds": preds_all,
        "known_gts": known_gts,
        "event_gts": event_gts,
        "background_scores": background_scores,
        "background_scores_by_class": background_scores_by_class,
        "background_pred_counts": background_pred_counts,
        "channels": channel_names,
    }


def _filter_preds(preds, threshold: float):
    return [
        [pred for pred in sample if float(pred[1]) >= threshold]
        for sample in preds
    ]


def _score_quantiles(scores: list[float]) -> dict:
    if not scores:
        return {}
    arr = np.asarray(scores, dtype=np.float64)
    return {
        "min": float(np.min(arr)),
        "p50": float(np.quantile(arr, 0.50)),
        "p90": float(np.quantile(arr, 0.90)),
        "p95": float(np.quantile(arr, 0.95)),
        "p99": float(np.quantile(arr, 0.99)),
        "max": float(np.max(arr)),
    }

# Public helper aliases. Keep underscore names as backward-compatible internals.
class_agnostic_preds = _class_agnostic_preds
event_recall_at_iou = _event_recall_at_iou
collect_predictions = _collect_predictions
filter_preds = _filter_preds
score_quantiles = _score_quantiles
