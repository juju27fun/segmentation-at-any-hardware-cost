"""Model construction and auxiliary-head helpers for P2 detection."""

from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np
import torch
import torch.nn as nn

from P2.p2.dataset import P2MultimodalDataset, load_label_file
from P2.p2.bootstrap import ensure_p1_on_path

ensure_p1_on_path()

from detseg.models import build_detector, scale_to_budget


class EventAuxDetector(nn.Module):
    """P2-only wrapper adding global auxiliary heads to FCOS outputs."""

    def __init__(
        self,
        detector: nn.Module,
        num_classes: int,
        enable_event_class: bool = False,
        enable_event_ordinal: bool = False,
    ) -> None:
        super().__init__()
        self.detector = detector
        self.num_classes = int(num_classes)
        self.enable_event_class = bool(enable_event_class)
        self.enable_event_ordinal = bool(enable_event_ordinal)
        self.strides = detector.strides
        per_level = 2 * self.num_classes + 2
        self.event_head = nn.Sequential(
            nn.LayerNorm(len(self.strides) * per_level),
            nn.Linear(len(self.strides) * per_level, 1),
        )
        if self.enable_event_class:
            self.event_class_head = nn.Sequential(
                nn.LayerNorm(len(self.strides) * per_level),
                nn.Linear(len(self.strides) * per_level, self.num_classes),
            )
        else:
            self.event_class_head = None
        if self.enable_event_ordinal:
            self.event_ordinal_head = nn.Sequential(
                nn.LayerNorm(len(self.strides) * per_level),
                nn.Linear(len(self.strides) * per_level, 1),
            )
        else:
            self.event_ordinal_head = None

    def forward(self, x: torch.Tensor) -> dict:
        out = self.detector(x)
        pooled = []
        for cls_logits, centerness in zip(out["cls_logits"], out["centernesses"]):
            pooled.extend(
                [
                    cls_logits.mean(dim=-1),
                    cls_logits.amax(dim=-1),
                    centerness.mean(dim=-1),
                    centerness.amax(dim=-1),
                ]
            )
        event_features = torch.cat(pooled, dim=1)
        out["event_logits"] = self.event_head(event_features).squeeze(1)
        if self.event_class_head is not None:
            out["event_class_logits"] = self.event_class_head(event_features)
        if self.event_ordinal_head is not None:
            out["event_ordinal"] = torch.sigmoid(self.event_ordinal_head(event_features).squeeze(1))
        return out


def _load_channels(root: pathlib.Path) -> list[str]:
    stats = json.loads((root / "feature_stats.json").read_text(encoding="utf-8"))
    return [str(ch) for ch in stats["channels"]]


def _select_channels(root: pathlib.Path, spec: str) -> tuple[list[int] | None, list[str]]:
    names = _load_channels(root)
    if spec == "all":
        return None, names
    requested = [item.strip() for item in spec.split(",") if item.strip()]
    idx = []
    for name in requested:
        if name not in names:
            raise ValueError(f"unknown channel {name!r}; available={names}")
        idx.append(names.index(name))
    return idx, requested


def _seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)


def _class_counts(dataset: P2MultimodalDataset, num_classes: int) -> np.ndarray:
    counts = np.zeros(num_classes, dtype=np.float64)
    for row in dataset.rows:
        labels = load_label_file(dataset.root / row["label_path"])
        for item in labels:
            cid = int(item[0].item())
            if 0 <= cid < num_classes:
                counts[cid] += 1.0
    return counts


def _resolve_class_weights(args: argparse.Namespace, train_set: P2MultimodalDataset) -> list[float]:
    spec = str(args.class_weights).strip().lower()
    if spec in {"", "none"}:
        return [1.0 for _ in range(args.num_classes)]
    if spec == "auto":
        counts = _class_counts(train_set, args.num_classes)
        present = counts > 0
        if not present.all():
            raise ValueError(f"cannot compute auto class weights with zero-count classes: {counts.tolist()}")
        mean_count = float(np.mean(counts[present]))
        weights = (mean_count / counts) ** float(args.class_weight_power)
        weights = weights / np.mean(weights)
        return [float(x) for x in weights]
    values = [float(item) for item in spec.split(",") if item.strip()]
    if len(values) != args.num_classes:
        raise ValueError(f"--class-weights needs {args.num_classes} values, got {values}")
    return values


def _resolve_float_weights(spec: str, num_classes: int, name: str) -> list[float] | None:
    text = str(spec).strip().lower()
    if text in {"", "none"}:
        return None
    values = [float(item) for item in text.split(",") if item.strip()]
    if len(values) != num_classes:
        raise ValueError(f"--{name} needs {num_classes} values, got {values}")
    if any(value <= 0 for value in values):
        raise ValueError(f"--{name} values must be positive, got {values}")
    return values


def _event_targets(targets: list[torch.Tensor], device: torch.device) -> torch.Tensor:
    values = [1.0 if len(target) else 0.0 for target in targets]
    return torch.tensor(values, dtype=torch.float32, device=device)


def _event_class_targets(
    targets: list[torch.Tensor],
    device: torch.device,
    num_classes: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    values = torch.zeros((len(targets), num_classes), dtype=torch.float32, device=device)
    valid = torch.zeros((len(targets),), dtype=torch.bool, device=device)
    for sample_idx, target in enumerate(targets):
        for row in target:
            cid = int(row[0].item())
            if 0 <= cid < num_classes:
                values[sample_idx, cid] = 1.0
                valid[sample_idx] = True
    return values, valid


def _event_ordinal_targets(
    targets: list[torch.Tensor],
    device: torch.device,
    num_classes: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    values = torch.zeros((len(targets),), dtype=torch.float32, device=device)
    valid = torch.zeros((len(targets),), dtype=torch.bool, device=device)
    denom = max(float(num_classes - 1), 1.0)
    for sample_idx, target in enumerate(targets):
        cids = [int(row[0].item()) for row in target if 0 <= int(row[0].item()) < num_classes]
        if cids:
            values[sample_idx] = float(np.mean(cids)) / denom
            valid[sample_idx] = True
    return values, valid


def _apply_event_aux_score(
    preds,
    out: dict,
    mode: str,
    score_thresh: float,
    gate_threshold: float = 0.5,
):
    if mode == "none" or "event_logits" not in out:
        return preds
    if mode not in {"product", "sqrt_product", "gate"}:
        raise ValueError(f"unsupported event aux score mode: {mode}")
    event_probs = torch.sigmoid(out["event_logits"]).detach().cpu().tolist()
    rescored = []
    for sample_preds, event_prob in zip(preds, event_probs):
        rows = []
        for cid, score, left, right in sample_preds:
            if mode == "product":
                new_score = float(score) * float(event_prob)
            elif mode == "sqrt_product":
                new_score = float(score) * float(event_prob) ** 0.5
            else:
                new_score = float(score) if float(event_prob) >= float(gate_threshold) else 0.0
            if new_score >= score_thresh:
                rows.append((cid, new_score, left, right))
        rescored.append(rows)
    return rescored


def _apply_event_class_aux_score(preds, out: dict, mode: str, score_thresh: float):
    if mode == "none" or "event_class_logits" not in out:
        return preds
    if mode not in {"product", "sqrt_product"}:
        raise ValueError(f"unsupported event class aux score mode: {mode}")
    class_probs = torch.sigmoid(out["event_class_logits"]).detach().cpu().numpy()
    rescored = []
    for sample_idx, sample_preds in enumerate(preds):
        rows = []
        for cid, score, left, right in sample_preds:
            cid = int(cid)
            class_prob = float(class_probs[sample_idx, cid]) if 0 <= cid < class_probs.shape[1] else 1.0
            if mode == "product":
                new_score = float(score) * class_prob
            else:
                new_score = float(score) * class_prob**0.5
            if new_score >= score_thresh:
                rows.append((cid, new_score, left, right))
        rescored.append(rows)
    return rescored


def _event_aux_metrics(event_probs: list[float], event_labels: list[int]) -> dict:
    if not event_probs:
        return {}
    event = [p for p, y in zip(event_probs, event_labels) if y == 1]
    background = [p for p, y in zip(event_probs, event_labels) if y == 0]
    out = {
        "event_aux_samples": len(event_probs),
        "event_aux_event_samples": len(event),
        "event_aux_background_samples": len(background),
    }
    if event:
        arr = np.asarray(event, dtype=np.float64)
        out.update(
            {
                "event_aux_event_prob_mean": float(np.mean(arr)),
                "event_aux_event_prob_p50": float(np.quantile(arr, 0.50)),
            }
        )
    if background:
        arr = np.asarray(background, dtype=np.float64)
        out.update(
            {
                "event_aux_background_prob_mean": float(np.mean(arr)),
                "event_aux_background_prob_p95": float(np.quantile(arr, 0.95)),
                "event_aux_background_fpr@0.5": float(np.mean(arr >= 0.5)),
            }
        )
    return out


def _event_class_aux_metrics(class_probs: list[list[float]], class_targets: list[list[float]]) -> dict:
    if not class_probs:
        return {}
    probs = np.asarray(class_probs, dtype=np.float64)
    targets = np.asarray(class_targets, dtype=np.float64)
    top1 = np.argmax(probs, axis=1)
    true_any = targets.sum(axis=1) > 0
    true_top = np.argmax(targets, axis=1)
    exact = np.mean((probs >= 0.5) == (targets > 0.5))
    return {
        "event_class_aux_samples": int(probs.shape[0]),
        "event_class_aux_top1_acc": float(np.mean(top1[true_any] == true_top[true_any])) if true_any.any() else 0.0,
        "event_class_aux_exact_match@0.5": float(exact),
        "event_class_aux_prob_mean": [float(x) for x in probs.mean(axis=0)],
    }


def _event_ordinal_metrics(preds: list[float], targets: list[float], num_classes: int) -> dict:
    if not preds:
        return {}
    pred_arr = np.asarray(preds, dtype=np.float64)
    target_arr = np.asarray(targets, dtype=np.float64)
    denom = max(float(num_classes - 1), 1.0)
    pred_cls = np.rint(np.clip(pred_arr * denom, 0, denom)).astype(np.int64)
    target_cls = np.rint(np.clip(target_arr * denom, 0, denom)).astype(np.int64)
    return {
        "event_ordinal_samples": int(pred_arr.size),
        "event_ordinal_mae": float(np.mean(np.abs(pred_arr - target_arr))),
        "event_ordinal_class_acc": float(np.mean(pred_cls == target_cls)),
        "event_ordinal_pred_mean": float(np.mean(pred_arr)),
    }


def _build_model(args, in_channels: int, num_classes: int, device: torch.device):
    backbone_kwargs = {"in_channels": in_channels, "final_stride": args.final_stride}
    budget_info = None
    if args.param_budget:
        backbone, budget_info = scale_to_budget(
            args.backbone,
            target_params=args.param_budget,
            tolerance=args.param_budget_tolerance,
            extra_kwargs=backbone_kwargs,
        )
        model = build_detector(
            args.backbone,
            num_classes=num_classes,
            head="fcos",
            use_fpn=True,
            backbone_instance=backbone,
        )
    else:
        model = build_detector(
            args.backbone,
            num_classes=num_classes,
            head="fcos",
            use_fpn=True,
            **backbone_kwargs,
        )
    event_aux_enabled = getattr(args, "event_aux_weight", 0.0) > 0.0 or getattr(args, "event_aux_enabled", False)
    event_class_aux_enabled = (
        getattr(args, "event_class_aux_weight", 0.0) > 0.0
        or getattr(args, "event_class_aux_enabled", False)
    )
    event_ordinal_aux_enabled = (
        getattr(args, "event_ordinal_aux_weight", 0.0) > 0.0
        or getattr(args, "event_ordinal_aux_enabled", False)
    )
    if event_aux_enabled or event_class_aux_enabled or event_ordinal_aux_enabled:
        model = EventAuxDetector(
            model,
            num_classes=num_classes,
            enable_event_class=event_class_aux_enabled,
            enable_event_ordinal=event_ordinal_aux_enabled,
        )
    return model.to(device), budget_info

# Public helper aliases. Keep underscore names as backward-compatible internals.
load_channels = _load_channels
select_channels = _select_channels
seed_worker = _seed_worker
class_counts = _class_counts
resolve_class_weights = _resolve_class_weights
resolve_float_weights = _resolve_float_weights
event_targets = _event_targets
event_class_targets = _event_class_targets
event_ordinal_targets = _event_ordinal_targets
apply_event_aux_score = _apply_event_aux_score
apply_event_class_aux_score = _apply_event_class_aux_score
event_aux_metrics = _event_aux_metrics
event_class_aux_metrics = _event_class_aux_metrics
event_ordinal_metrics = _event_ordinal_metrics
build_model = _build_model
