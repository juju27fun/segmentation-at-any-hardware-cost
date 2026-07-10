"""Prediction collection and metric helpers for P2 detectors."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from P2.p2.bootstrap import ensure_p1_on_path

ensure_p1_on_path()

from detseg.metrics import compute_map1d, decode_fcos_predictions
from P2.p2.modeling import (
    apply_event_aux_score,
    apply_event_class_aux_score,
    event_aux_metrics,
    event_class_aux_metrics,
    event_class_targets,
    event_ordinal_metrics,
    event_ordinal_targets,
    event_targets,
)

def _predictions_and_gts(
    model,
    loader,
    device,
    input_length,
    num_classes,
    score_thresh,
    event_aux_score_mode,
    event_aux_gate_threshold,
    event_class_aux_score_mode,
):
    model.eval()
    preds_all = []
    gts_known = []
    gts_all_event = []
    background_with_fp = 0
    background_total = 0
    event_aux_probs = []
    event_aux_labels = []
    event_class_probs = []
    event_class_target_rows = []
    event_ordinal_preds = []
    event_ordinal_target_values = []
    with torch.no_grad():
        for features, targets, _rows in loader:
            features = features.to(device)
            out = model(features)
            preds = decode_fcos_predictions(
                out,
                strides=tuple(int(s) for s in model.strides),
                input_length=input_length,
                num_classes=num_classes,
                score_thresh=score_thresh,
            )
            preds = apply_event_aux_score(
                preds,
                out,
                event_aux_score_mode,
                score_thresh,
                event_aux_gate_threshold,
            )
            preds = apply_event_class_aux_score(preds, out, event_class_aux_score_mode, score_thresh)
            preds_all.extend(preds)
            for sample_preds, tgt in zip(preds, targets):
                known_rows = []
                all_rows = []
                for row in tgt:
                    cid = int(row[0].item())
                    center = float(row[1].item())
                    width = float(row[2].item())
                    left = (center - width / 2.0) * input_length
                    right = (center + width / 2.0) * input_length
                    all_rows.append((0, left, right))
                    if 0 <= cid < num_classes:
                        known_rows.append((cid, left, right))
                if not all_rows:
                    background_total += 1
                    if sample_preds:
                        background_with_fp += 1
                gts_known.append(known_rows)
                gts_all_event.append(all_rows)
            if "event_logits" in out:
                probs = torch.sigmoid(out["event_logits"]).detach().cpu().tolist()
                labels = [1 if len(target) else 0 for target in targets]
                event_aux_probs.extend(float(p) for p in probs)
                event_aux_labels.extend(labels)
            if "event_class_logits" in out:
                targets_tensor, valid = event_class_targets(targets, torch.device("cpu"), num_classes)
                probs = torch.sigmoid(out["event_class_logits"]).detach().cpu()
                if valid.any():
                    event_class_probs.extend(probs[valid].tolist())
                    event_class_target_rows.extend(targets_tensor[valid].tolist())
            if "event_ordinal" in out:
                targets_tensor, valid = event_ordinal_targets(targets, torch.device("cpu"), num_classes)
                values = out["event_ordinal"].detach().cpu()
                if valid.any():
                    event_ordinal_preds.extend(float(x) for x in values[valid].tolist())
                    event_ordinal_target_values.extend(float(x) for x in targets_tensor[valid].tolist())
    fp_rate = background_with_fp / background_total if background_total else None
    aux_metrics = event_aux_metrics(event_aux_probs, event_aux_labels)
    aux_metrics.update(event_class_aux_metrics(event_class_probs, event_class_target_rows))
    aux_metrics.update(event_ordinal_metrics(event_ordinal_preds, event_ordinal_target_values, num_classes))
    return preds_all, gts_known, gts_all_event, fp_rate, aux_metrics


def _class_agnostic_preds(preds):
    out = []
    for sample in preds:
        out.append([(0, float(score), float(left), float(right)) for _cid, score, left, right in sample])
    return out


def _evaluate(
    model,
    loader,
    loss_fn,
    device,
    input_length,
    num_classes,
    score_thresh,
    event_aux_weight: float,
    event_aux_score_mode: str,
    event_aux_gate_threshold: float,
    event_class_aux_weight: float,
    event_class_aux_score_mode: str,
    event_ordinal_aux_weight: float,
):
    model.eval()
    total_loss = 0.0
    n_batches = 0
    with torch.no_grad():
        for features, targets, _rows in loader:
            features = features.to(device)
            targets = [target.to(device) for target in targets]
            out = model(features)
            loss, _ = loss_fn(out, targets, input_length=input_length)
            if "event_logits" in out:
                event_loss = F.binary_cross_entropy_with_logits(
                    out["event_logits"],
                    event_targets(targets, device),
                )
                loss = loss + event_aux_weight * event_loss
            if "event_class_logits" in out:
                class_targets, class_valid = event_class_targets(targets, device, num_classes)
                if class_valid.any():
                    class_loss = F.binary_cross_entropy_with_logits(
                        out["event_class_logits"][class_valid],
                        class_targets[class_valid],
                    )
                    loss = loss + event_class_aux_weight * class_loss
            if "event_ordinal" in out:
                ordinal_targets, ordinal_valid = event_ordinal_targets(targets, device, num_classes)
                if ordinal_valid.any():
                    ordinal_loss = F.smooth_l1_loss(
                        out["event_ordinal"][ordinal_valid],
                        ordinal_targets[ordinal_valid],
                    )
                    loss = loss + event_ordinal_aux_weight * ordinal_loss
            total_loss += float(loss.item())
            n_batches += 1
    preds, known_gts, event_gts, fp_rate, aux_metrics = _predictions_and_gts(
        model,
        loader,
        device,
        input_length,
        num_classes,
        score_thresh,
        event_aux_score_mode,
        event_aux_gate_threshold,
        event_class_aux_score_mode,
    )
    known_map = compute_map1d(
        preds,
        known_gts,
        num_classes=num_classes,
        iou_thresholds=(0.3, 0.5, 0.7),
    )
    event_map = compute_map1d(
        _class_agnostic_preds(preds),
        event_gts,
        num_classes=1,
        iou_thresholds=(0.5,),
    )
    return total_loss / max(n_batches, 1), known_map, event_map, fp_rate, aux_metrics

# Public helper aliases. Keep underscore names as backward-compatible internals.
predictions_and_gts = _predictions_and_gts
class_agnostic_preds = _class_agnostic_preds
evaluate = _evaluate
