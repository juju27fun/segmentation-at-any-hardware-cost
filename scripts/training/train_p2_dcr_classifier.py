#!/usr/bin/env python3
"""Train a standalone P2 DCR crop classifier."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

from p2.dcr import BACKGROUND_CLASS, P2DCRClassifier, P2DCRDataset, aggregate_training_metrics, dcr_class_weights


def _forward(model, crops, metadata):
    return model(crops, metadata if getattr(model, "use_metadata", False) else None)


def _event_weights(
    labels: np.ndarray,
    *,
    background_multiplier: float = 1.0,
    event_multiplier: float = 1.0,
) -> torch.Tensor:
    bg = float(np.sum(labels == BACKGROUND_CLASS))
    event = float(np.sum(labels != BACKGROUND_CLASS))
    total = max(bg + event, 1.0)
    weights = np.asarray(
        [
            total / max(2.0 * bg, 1.0),
            total / max(2.0 * event, 1.0),
        ],
        dtype=np.float32,
    )
    weights[0] *= float(background_multiplier)
    weights[1] *= float(event_multiplier)
    return torch.tensor(weights, dtype=torch.float32)


def _class_weights(labels: np.ndarray) -> torch.Tensor:
    event_labels = labels[labels < BACKGROUND_CLASS]
    return dcr_class_weights(event_labels, num_outputs=BACKGROUND_CLASS)[:BACKGROUND_CLASS]


def _dcr_loss(
    out: dict,
    target: torch.Tensor,
    *,
    event_loss_mode: str,
    focal_gamma: float,
    event_weight: torch.Tensor | None,
    class_weights: torch.Tensor | None,
    class_loss_weight: float,
) -> tuple[torch.Tensor, dict]:
    event_target = (target != BACKGROUND_CLASS).to(dtype=torch.float32)
    event_logits = out["event_logits"]
    if event_loss_mode == "focal":
        bce = F.binary_cross_entropy_with_logits(event_logits, event_target, reduction="none")
        prob = torch.sigmoid(event_logits)
        pt = torch.where(event_target > 0.5, prob, 1.0 - prob)
        event_loss_rows = ((1.0 - pt).clamp(min=1e-6) ** float(focal_gamma)) * bce
        if event_weight is not None:
            weights = torch.where(event_target > 0.5, event_weight[1], event_weight[0])
            event_loss_rows = event_loss_rows * weights
        event_loss = event_loss_rows.mean()
    elif event_loss_mode == "weighted_bce":
        weights = None
        if event_weight is not None:
            weights = torch.where(event_target > 0.5, event_weight[1], event_weight[0])
        event_loss = F.binary_cross_entropy_with_logits(event_logits, event_target, weight=weights)
    elif event_loss_mode == "bce":
        event_loss = F.binary_cross_entropy_with_logits(event_logits, event_target)
    else:
        raise ValueError(f"unsupported event loss mode: {event_loss_mode}")

    class_mask = target < BACKGROUND_CLASS
    if class_mask.any():
        class_loss = F.cross_entropy(out["class_logits"][class_mask], target[class_mask], weight=class_weights)
    else:
        class_loss = out["class_logits"].sum() * 0.0
    total = event_loss + float(class_loss_weight) * class_loss
    return total, {"event_loss": float(event_loss.item()), "class_loss": float(class_loss.item())}


def _combined_predictions(out: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    event_prob = torch.sigmoid(out["event_logits"])
    event_pred = event_prob >= 0.5
    class_pred = out["class_logits"].argmax(dim=1)
    combined = torch.where(event_pred, class_pred, torch.full_like(class_pred, BACKGROUND_CLASS))
    return combined, event_pred, class_pred


def _metrics_by_kind(labels: list[int], preds: list[int], kinds: list[str]) -> dict:
    out = {}
    for kind in sorted(set(kinds)):
        idx = [pos for pos, value in enumerate(kinds) if value == kind]
        if not idx:
            continue
        kind_labels = np.asarray([labels[pos] for pos in idx], dtype=np.int64)
        kind_preds = np.asarray([preds[pos] for pos in idx], dtype=np.int64)
        out[kind] = aggregate_training_metrics(kind_labels, kind_preds, 0.0)
        out[kind]["samples"] = int(len(idx))
    return out


def _evaluate(
    model,
    loader,
    device,
    *,
    event_loss_mode: str,
    focal_gamma: float,
    event_weight: torch.Tensor | None,
    class_weights: torch.Tensor | None,
    class_loss_weight: float,
) -> dict:
    model.eval()
    total_loss = 0.0
    event_loss_total = 0.0
    class_loss_total = 0.0
    labels = []
    preds = []
    kinds = []
    event_targets = []
    event_preds = []
    class_targets = []
    class_preds = []
    n = 0
    with torch.no_grad():
        for crops, metadata, target, kind in loader:
            crops = crops.to(device)
            metadata = metadata.to(device)
            target = target.to(device)
            out = _forward(model, crops, metadata)
            loss, parts = _dcr_loss(
                out,
                target,
                event_loss_mode=event_loss_mode,
                focal_gamma=focal_gamma,
                event_weight=event_weight,
                class_weights=class_weights,
                class_loss_weight=class_loss_weight,
            )
            combined, event_pred, class_pred = _combined_predictions(out)
            total_loss += float(loss.item()) * int(target.numel())
            event_loss_total += parts["event_loss"] * int(target.numel())
            class_loss_total += parts["class_loss"] * int(target.numel())
            n += int(target.numel())
            labels.extend(target.detach().cpu().numpy().tolist())
            preds.extend(combined.detach().cpu().numpy().tolist())
            event_target = target != BACKGROUND_CLASS
            event_targets.extend(event_target.detach().cpu().numpy().astype(np.int64).tolist())
            event_preds.extend(event_pred.detach().cpu().numpy().astype(np.int64).tolist())
            mask = target < BACKGROUND_CLASS
            class_targets.extend(target[mask].detach().cpu().numpy().tolist())
            class_preds.extend(class_pred[mask].detach().cpu().numpy().tolist())
            kinds.extend([str(item) for item in kind])

    out = aggregate_training_metrics(
        np.asarray(labels, dtype=np.int64),
        np.asarray(preds, dtype=np.int64),
        total_loss / max(n, 1),
    )
    event_targets_arr = np.asarray(event_targets, dtype=np.int64)
    event_preds_arr = np.asarray(event_preds, dtype=np.int64)
    bg_mask = event_targets_arr == 0
    ev_mask = event_targets_arr == 1
    out["event_loss"] = event_loss_total / max(n, 1)
    out["class_loss"] = class_loss_total / max(n, 1)
    out["event_accuracy"] = float(np.mean(event_targets_arr == event_preds_arr)) if event_targets else 0.0
    out["background_accuracy"] = float(np.mean(event_preds_arr[bg_mask] == 0)) if bg_mask.any() else 0.0
    out["event_recall"] = float(np.mean(event_preds_arr[ev_mask] == 1)) if ev_mask.any() else 0.0
    out["class_accuracy_event"] = (
        float(np.mean(np.asarray(class_targets) == np.asarray(class_preds))) if class_targets else 0.0
    )
    out["by_kind"] = _metrics_by_kind(labels, preds, kinds)
    return out


def _selection_score(metrics: dict) -> tuple[float, str]:
    bg = float(metrics.get("background_accuracy", 0.0))
    cls = float(metrics.get("class_accuracy_event", 0.0))
    return (bg + cls) / 2.0, "background_class_balanced_accuracy"


def _sampler_weights(
    labels: np.ndarray,
    mode: str,
    *,
    kinds: np.ndarray | None = None,
    metadata: np.ndarray | None = None,
    background_multiplier: float = 1.0,
    event_multiplier: float = 1.0,
    hard_background_multiplier: float = 1.0,
    score_power: float = 0.0,
) -> np.ndarray:
    if mode == "event_balanced":
        bg = float(np.sum(labels == BACKGROUND_CLASS))
        event = float(np.sum(labels != BACKGROUND_CLASS))
        return np.asarray(
            [1.0 / max(bg if int(label) == BACKGROUND_CLASS else event, 1.0) for label in labels],
            dtype=np.float64,
        )
    if mode == "hard_background_boost":
        bg = float(np.sum(labels == BACKGROUND_CLASS))
        event = float(np.sum(labels != BACKGROUND_CLASS))
        weights = np.asarray(
            [1.0 / max(bg if int(label) == BACKGROUND_CLASS else event, 1.0) for label in labels],
            dtype=np.float64,
        )
        labels_arr = np.asarray(labels)
        bg_mask = labels_arr == BACKGROUND_CLASS
        event_mask = ~bg_mask
        weights[bg_mask] *= float(background_multiplier)
        weights[event_mask] *= float(event_multiplier)
        if kinds is not None:
            kind_arr = np.asarray(kinds).astype("U32")
            hard_bg_mask = bg_mask & (kind_arr == "hard_background")
            weights[hard_bg_mask] *= float(hard_background_multiplier)
        if metadata is not None and float(score_power) > 0.0:
            metadata_arr = np.asarray(metadata)
            if metadata_arr.ndim == 2 and metadata_arr.shape[0] == labels_arr.shape[0] and metadata_arr.shape[1] > 1:
                scores = np.clip(metadata_arr[:, 1].astype(np.float64, copy=False), 0.0, 1.0)
                weights[bg_mask] *= np.power(1.0 + scores[bg_mask], float(score_power))
        return weights
    counts = np.bincount(labels, minlength=BACKGROUND_CLASS + 1).astype(np.float64)
    return np.asarray([1.0 / max(counts[int(label)], 1.0) for label in labels], dtype=np.float64)


def train(args: argparse.Namespace) -> dict:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    train_set = P2DCRDataset(Path(args.dataset_dir) / "train_dcr.npz")
    val_set = P2DCRDataset(Path(args.dataset_dir) / "val_dcr.npz")
    in_channels = int(train_set.crops.shape[1])
    crop_len = int(train_set.crops.shape[2])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gen = torch.Generator()
    gen.manual_seed(args.seed)
    sampler = None
    shuffle = True
    if args.balanced_sampler:
        weights = _sampler_weights(
            train_set.labels,
            args.sampler_mode,
            kinds=train_set.kinds,
            metadata=train_set.metadata,
            background_multiplier=args.background_sampler_multiplier,
            event_multiplier=args.event_sampler_multiplier,
            hard_background_multiplier=args.hard_background_sampler_multiplier,
            score_power=args.score_sampler_power,
        )
        sampler = WeightedRandomSampler(
            torch.tensor(weights, dtype=torch.double),
            num_samples=len(weights),
            replacement=True,
            generator=gen,
        )
        shuffle = False
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=shuffle, sampler=sampler)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False)
    model_args = {
        "in_channels": in_channels,
        "num_classes": 3,
        "crop_len": crop_len,
        "metadata_dim": int(train_set.metadata.shape[1]),
        "hidden": args.hidden,
        "use_metadata": args.use_metadata,
    }
    model = P2DCRClassifier(**model_args).to(device)
    event_weight = (
        _event_weights(
            train_set.labels,
            background_multiplier=args.background_loss_multiplier,
            event_multiplier=args.event_loss_multiplier,
        ).to(device)
        if args.weighted_loss
        else None
    )
    class_weights = _class_weights(train_set.labels).to(device) if args.weighted_loss else None
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    best_val = -1.0
    best_selection_metric = None
    best_state = None
    history = []
    t0 = time.time()
    max_steps = args.max_steps if args.max_steps and args.max_steps > 0 else None
    step = 0
    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        seen = 0
        for crops, metadata, target, _kind in train_loader:
            crops = crops.to(device)
            metadata = metadata.to(device)
            target = target.to(device)
            optimizer.zero_grad(set_to_none=True)
            out = _forward(model, crops, metadata)
            loss, _parts = _dcr_loss(
                out,
                target,
                event_loss_mode=args.event_loss,
                focal_gamma=args.focal_gamma,
                event_weight=event_weight,
                class_weights=class_weights,
                class_loss_weight=args.class_loss_weight,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip_norm)
            optimizer.step()
            total += float(loss.item()) * int(target.numel())
            seen += int(target.numel())
            step += 1
            if max_steps is not None and step >= max_steps:
                break
        val_metrics = _evaluate(
            model,
            val_loader,
            device,
            event_loss_mode=args.event_loss,
            focal_gamma=args.focal_gamma,
            event_weight=event_weight,
            class_weights=class_weights,
            class_loss_weight=args.class_loss_weight,
        )
        selection_score, selection_metric = _selection_score(val_metrics)
        train_loss = total / max(seen, 1)
        history.append({"epoch": epoch, "train_loss": train_loss, **{f"val_{k}": v for k, v in val_metrics.items()}})
        if selection_score > best_val:
            best_val = selection_score
            best_selection_metric = selection_metric
            best_state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
        if max_steps is not None and step >= max_steps:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    train_metrics = _evaluate(
        model,
        train_loader,
        device,
        event_loss_mode=args.event_loss,
        focal_gamma=args.focal_gamma,
        event_weight=event_weight,
        class_weights=class_weights,
        class_loss_weight=args.class_loss_weight,
    )
    val_metrics = _evaluate(
        model,
        val_loader,
        device,
        event_loss_mode=args.event_loss,
        focal_gamma=args.focal_gamma,
        event_weight=event_weight,
        class_weights=class_weights,
        class_loss_weight=args.class_loss_weight,
    )
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "p2_dcr_classifier_best.pth"
    torch.save(
        {
            "model_state": model.state_dict(),
            "model_args": model_args,
            "class_names": ["2um", "4um", "10um"],
            "output_schema": "event_logit_plus_class_logits_v2",
            "dataset_dir": args.dataset_dir,
        },
        checkpoint_path,
    )
    summary = {
        "checkpoint": str(checkpoint_path),
        "dataset_dir": args.dataset_dir,
        "epochs": args.epochs,
        "steps": step,
        "batch_size": args.batch_size,
        "weighted_loss": args.weighted_loss,
        "balanced_sampler": args.balanced_sampler,
        "sampler_mode": args.sampler_mode,
        "event_loss": args.event_loss,
        "focal_gamma": args.focal_gamma,
        "event_weights": event_weight.detach().cpu().tolist() if event_weight is not None else None,
        "background_loss_multiplier": args.background_loss_multiplier,
        "event_loss_multiplier": args.event_loss_multiplier,
        "class_weights": class_weights.detach().cpu().tolist() if class_weights is not None else None,
        "class_loss_weight": args.class_loss_weight,
        "background_sampler_multiplier": args.background_sampler_multiplier,
        "event_sampler_multiplier": args.event_sampler_multiplier,
        "hard_background_sampler_multiplier": args.hard_background_sampler_multiplier,
        "score_sampler_power": args.score_sampler_power,
        "metadata_enabled": args.use_metadata,
        "best_val_selection_score": best_val,
        "best_val_selection_metric": best_selection_metric,
        "train": train_metrics,
        "val": val_metrics,
        "history": history,
        "total_training_time_sec": time.time() - t0,
    }
    (output_dir / "p2_dcr_training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "history"}, indent=2))
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", required=True)
    parser.add_argument("--output-dir", default="artifacts/segmentation-at-any-hardware-cost/p2_dcr_tuning")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip-norm", type=float, default=1.0)
    parser.add_argument("--weighted-loss", action="store_true", default=True)
    parser.add_argument("--no-weighted-loss", dest="weighted_loss", action="store_false")
    parser.add_argument("--balanced-sampler", action="store_true")
    parser.add_argument(
        "--sampler-mode",
        choices=["event_balanced", "label_balanced", "hard_background_boost"],
        default="event_balanced",
    )
    parser.add_argument("--event-loss", choices=["weighted_bce", "focal", "bce"], default="focal")
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument("--background-loss-multiplier", type=float, default=1.0)
    parser.add_argument("--event-loss-multiplier", type=float, default=1.0)
    parser.add_argument("--class-loss-weight", type=float, default=1.0)
    parser.add_argument("--background-sampler-multiplier", type=float, default=1.0)
    parser.add_argument("--event-sampler-multiplier", type=float, default=1.0)
    parser.add_argument("--hard-background-sampler-multiplier", type=float, default=1.0)
    parser.add_argument("--score-sampler-power", type=float, default=0.0)
    parser.add_argument("--use-metadata", action="store_true")
    parser.add_argument("--no-metadata", action="store_false", dest="use_metadata", help=argparse.SUPPRESS)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    train(parse_args())


if __name__ == "__main__":
    main()
