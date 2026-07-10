#!/usr/bin/env python3
"""Train the first P2 multimodal detector.

This is intentionally narrow: P2 v0 uses cached multi-channel features,
TCN+FCOS, known classes ``2um/4um/10um``, and P2 ambiguous rows marked as
``class_id=-1, class_weight=0``.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

from p2.bootstrap import ensure_p1_on_path

ensure_p1_on_path()

from p2.dataset import P2MultimodalDataset, p2_collate  # noqa: E402
from p2.dataset import load_label_file  # noqa: E402
from detseg.losses import FCOS1DLoss  # noqa: E402

from p2.evaluation import evaluate
from p2.modeling import (
    build_model,
    resolve_class_weights,
    resolve_float_weights,
    seed_worker,
    event_class_targets,
    event_ordinal_targets,
    event_targets,
    select_channels,
)

try:
    import yaml
except Exception:  # pragma: no cover - optional runtime dependency.
    yaml = None


def _load_dataset_metadata(data_root: pathlib.Path) -> dict:
    path = data_root / "dataset.yaml"
    if not path.is_file():
        return {}
    if yaml is None:
        return {}
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _max_label_width(dataset: P2MultimodalDataset, row: dict) -> float:
    labels = load_label_file(dataset.root / row["label_path"])
    if len(labels) == 0:
        return 0.0
    return max(float(item[2].item()) for item in labels)


def _is_background_row(row: dict) -> bool:
    return str(row.get("source_kind", "")).startswith("background")


def train(args: argparse.Namespace) -> dict:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_root = pathlib.Path(args.data_dir)
    channel_indices, channel_names = select_channels(data_root, args.channels)
    train_set = P2MultimodalDataset(data_root, "train", channel_indices=channel_indices)
    val_set = P2MultimodalDataset(data_root, "val", channel_indices=channel_indices)
    test_set = P2MultimodalDataset(data_root, "test", channel_indices=channel_indices)
    input_length = int(train_set[0][0].shape[-1])
    in_channels = int(train_set[0][0].shape[0])
    dataset_meta = _load_dataset_metadata(data_root)

    gen = torch.Generator()
    gen.manual_seed(args.seed)
    sampler = None
    shuffle_train = True
    if args.background_sample_weight != 1.0 or args.long_event_sample_weight != 1.0:
        weights = []
        for row in train_set.rows:
            weight = 1.0
            if _is_background_row(row):
                weight *= float(args.background_sample_weight)
            elif _max_label_width(train_set, row) >= float(args.long_event_min_width):
                weight *= float(args.long_event_sample_weight)
            weights.append(weight)
        sampler = WeightedRandomSampler(
            torch.tensor(weights, dtype=torch.double),
            num_samples=len(weights),
            replacement=True,
            generator=gen,
        )
        shuffle_train = False
    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=shuffle_train,
        sampler=sampler,
        num_workers=args.num_workers,
        collate_fn=p2_collate,
        worker_init_fn=seed_worker,
        generator=gen,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=p2_collate,
        worker_init_fn=seed_worker,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=p2_collate,
        worker_init_fn=seed_worker,
    )

    model, budget_info = build_model(args, in_channels, args.num_classes, device)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    budget_summary = dict(budget_info) if budget_info is not None else None
    if budget_summary is not None:
        backbone_params = int(budget_summary.get("params", 0))
        budget_summary["scope"] = "backbone"
        budget_summary["backbone_params"] = backbone_params
        budget_summary["full_model_params"] = int(trainable_params)
        budget_summary["head_aux_params"] = int(trainable_params - backbone_params)
    class_weights = resolve_class_weights(args, train_set)
    scale_ord_class_weights = resolve_float_weights(
        args.scale_ord_class_weights,
        args.num_classes,
        "scale-ord-class-weights",
    )
    loss_fn = FCOS1DLoss(
        num_classes=args.num_classes,
        strides=tuple(int(s) for s in model.strides),
        range_multipliers=(
            tuple(float(item) for item in args.fcos_range_multipliers.split(",") if item.strip())
            if args.fcos_range_multipliers.strip().lower() not in {"", "none"}
            else None
        ),
        lambda_cls=args.lambda_cls,
        lambda_bbox=args.lambda_bbox,
        lambda_ctr=args.lambda_ctr,
        class_weights=class_weights,
        lambda_scale_ord=args.lambda_scale_ord,
        scale_ord_margin=args.scale_ord_margin,
        scale_ord_class_weights=scale_ord_class_weights,
        long_bbox_loss_weight=args.long_bbox_loss_weight,
        long_bbox_min_width=args.long_bbox_min_width,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    output_dir = pathlib.Path(args.output_dir)
    runs_dir = output_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    run_tag = f"{args.backbone}-fcos-p2-seed{args.seed}-{args.run_id}"
    best_val = -1.0
    best_state = None
    history = []
    t0 = time.time()
    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        n_batches = 0
        for features, targets, _rows in train_loader:
            features = features.to(device)
            targets = [target.to(device) for target in targets]
            optimizer.zero_grad(set_to_none=True)
            out = model(features)
            loss, _parts = loss_fn(out, targets, input_length=input_length)
            if "event_logits" in out:
                event_loss = F.binary_cross_entropy_with_logits(
                    out["event_logits"],
                    event_targets(targets, device),
                )
                loss = loss + args.event_aux_weight * event_loss
            if "event_class_logits" in out:
                class_targets, class_valid = event_class_targets(targets, device, args.num_classes)
                if class_valid.any():
                    class_loss = F.binary_cross_entropy_with_logits(
                        out["event_class_logits"][class_valid],
                        class_targets[class_valid],
                    )
                    loss = loss + args.event_class_aux_weight * class_loss
            if "event_ordinal" in out:
                ordinal_targets, ordinal_valid = event_ordinal_targets(targets, device, args.num_classes)
                if ordinal_valid.any():
                    ordinal_loss = F.smooth_l1_loss(
                        out["event_ordinal"][ordinal_valid],
                        ordinal_targets[ordinal_valid],
                    )
                    loss = loss + args.event_ordinal_aux_weight * ordinal_loss
            loss.backward()
            if args.grad_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip_norm)
            optimizer.step()
            total += float(loss.item())
            n_batches += 1
        val_loss, val_map, val_event, val_fp, val_aux = evaluate(
            model,
            val_loader,
            loss_fn,
            device,
            input_length,
            args.num_classes,
            args.score_thresh,
            args.event_aux_weight,
            args.event_aux_score_mode,
            args.event_aux_gate_threshold,
            args.event_class_aux_weight,
            args.event_class_aux_score_mode,
            args.event_ordinal_aux_weight,
        )
        val_map50 = float(val_map["mAP@0.5"])
        history.append(
            {
                "epoch": epoch,
                "train_loss": total / max(n_batches, 1),
                "val_loss": val_loss,
                "val_mAP@0.5": val_map50,
                "val_event_AP@0.5": float(val_event["mAP@0.5"]),
                "val_background_fp_rate": val_fp,
                **{f"val_{k}": v for k, v in val_aux.items()},
            }
        )
        if val_map50 > best_val:
            best_val = val_map50
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    test_loss, test_map, test_event, test_fp, test_aux = evaluate(
        model,
        test_loader,
        loss_fn,
        device,
        input_length,
        args.num_classes,
        args.score_thresh,
        args.event_aux_weight,
        args.event_aux_score_mode,
        args.event_aux_gate_threshold,
        args.event_class_aux_weight,
        args.event_class_aux_score_mode,
        args.event_ordinal_aux_weight,
    )
    summary = {
        "run_tag": run_tag,
        "dataset": args.data_dir,
        "dataset_augmentation": dataset_meta.get("augmentation", {}),
        "dataset_provenance": dataset_meta.get("provenance", {}),
        "dataset_splits": dataset_meta.get("splits", {}),
        "channels": channel_names,
        "in_channels": in_channels,
        "input_length": input_length,
        "backbone": args.backbone,
        "head": "fcos",
        "final_stride": args.final_stride,
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "background_sample_weight": args.background_sample_weight,
        "long_event_sample_weight": args.long_event_sample_weight,
        "long_event_min_width": args.long_event_min_width,
        "class_weights": class_weights,
        "class_weights_spec": args.class_weights,
        "class_weight_power": args.class_weight_power,
        "fcos_range_multipliers": args.fcos_range_multipliers,
        "fcos_regress_ranges": [list(row) for row in loss_fn.regress_ranges],
        "long_bbox_loss_weight": args.long_bbox_loss_weight,
        "long_bbox_min_width": args.long_bbox_min_width,
        "lambda_scale_ord": args.lambda_scale_ord,
        "scale_ord_margin": args.scale_ord_margin,
        "scale_ord_class_weights": scale_ord_class_weights or [1.0] * args.num_classes,
        "scale_ord_class_weights_spec": args.scale_ord_class_weights,
        "event_aux_enabled": args.event_aux_weight > 0.0,
        "event_aux_weight": args.event_aux_weight,
        "event_aux_score_mode": args.event_aux_score_mode,
        "event_aux_gate_threshold": args.event_aux_gate_threshold,
        "event_class_aux_enabled": args.event_class_aux_weight > 0.0,
        "event_class_aux_weight": args.event_class_aux_weight,
        "event_class_aux_score_mode": args.event_class_aux_score_mode,
        "event_ordinal_aux_enabled": args.event_ordinal_aux_weight > 0.0,
        "event_ordinal_aux_weight": args.event_ordinal_aux_weight,
        "param_budget": args.param_budget,
        "param_budget_tolerance": args.param_budget_tolerance,
        "param_budget_info": budget_summary,
        "param_budget_scope": "backbone" if budget_summary is not None else None,
        "model_size_params": int(trainable_params),
        "params": int(trainable_params),
        "best_val_mAP@0.5": best_val,
        "test_loss": test_loss,
        "test_mAP@0.3": float(test_map["mAP@0.3"]),
        "test_mAP@0.5": float(test_map["mAP@0.5"]),
        "test_mAP@0.7": float(test_map["mAP@0.7"]),
        "test_event_AP@0.5": float(test_event["mAP@0.5"]),
        "test_background_fp_rate": test_fp,
        **{f"test_{k}": v for k, v in test_aux.items()},
        "history": history,
        "total_training_time_sec": time.time() - t0,
    }
    (runs_dir / f"{run_tag}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    torch.save(model.state_dict(), output_dir / f"{run_tag}_best.pth")
    print(json.dumps({k: v for k, v in summary.items() if k != "history"}, indent=2))
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--output-dir", default="artifacts/segmentation-at-any-hardware-cost/p2_v0_tcn_fcos_multimodal")
    parser.add_argument("--channels", default="all", help="'all' or comma-separated feature channel names.")
    parser.add_argument("--backbone", default="tcn1d", choices=["tcn1d", "fcn1d", "conv1d_gap", "inception1d"])
    parser.add_argument("--num-classes", type=int, default=3)
    parser.add_argument("--final-stride", type=int, default=32)
    parser.add_argument("--param-budget", type=int, default=500000)
    parser.add_argument("--param-budget-tolerance", type=float, default=0.25)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--background-sample-weight", type=float, default=1.0)
    parser.add_argument(
        "--long-event-sample-weight",
        type=float,
        default=1.0,
        help="WeightedRandomSampler multiplier for event samples with normalized width >= --long-event-min-width.",
    )
    parser.add_argument(
        "--long-event-min-width",
        type=float,
        default=0.50,
        help="Normalized label-width cutoff for --long-event-sample-weight.",
    )
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip-norm", type=float, default=1.0)
    parser.add_argument("--lambda-cls", type=float, default=0.5)
    parser.add_argument("--lambda-bbox", type=float, default=1.0)
    parser.add_argument("--lambda-ctr", type=float, default=1.0)
    parser.add_argument(
        "--fcos-range-multipliers",
        default="none",
        help=(
            "Comma-separated FCOS range boundaries as multiples of the coarsest stride. "
            "For strides 8,16,32, '32,64' gives ranges 0-1024,1024-2048,2048-inf. "
            "Use 'none' for the loss default."
        ),
    )
    parser.add_argument(
        "--long-bbox-loss-weight",
        type=float,
        default=1.0,
        help="IoU/bbox loss multiplier for positives whose GT normalized width >= --long-bbox-min-width.",
    )
    parser.add_argument(
        "--long-bbox-min-width",
        type=float,
        default=0.50,
        help="Normalized label-width cutoff for --long-bbox-loss-weight.",
    )
    parser.add_argument(
        "--lambda-scale-ord",
        type=float,
        default=0.0,
        help="Weight for dense FCOS ordinal scale-margin regularization. Disabled at 0.",
    )
    parser.add_argument(
        "--scale-ord-margin",
        type=float,
        default=0.5,
        help="Per-class-distance logit margin for --lambda-scale-ord.",
    )
    parser.add_argument(
        "--scale-ord-class-weights",
        default="none",
        help=(
            "Optional comma-separated true-class weights for dense scale ordinal "
            "regularization, e.g. 1,1,2. Only used when --lambda-scale-ord > 0."
        ),
    )
    parser.add_argument(
        "--class-weights",
        default="none",
        help="'none', 'auto', or comma-separated positive class weights for FCOS classification.",
    )
    parser.add_argument(
        "--class-weight-power",
        type=float,
        default=0.5,
        help="Exponent for inverse-frequency auto class weights; 0.5 is sqrt inverse frequency.",
    )
    parser.add_argument(
        "--event-aux-weight",
        type=float,
        default=0.0,
        help="Weight for the P2 global event/no-event auxiliary BCE loss. Disabled at 0.",
    )
    parser.add_argument(
        "--event-aux-score-mode",
        default="none",
        choices=["none", "product", "sqrt_product", "gate"],
        help="How to combine the auxiliary event probability with FCOS detection scores.",
    )
    parser.add_argument(
        "--event-aux-gate-threshold",
        type=float,
        default=0.5,
        help="Event probability cutoff for --event-aux-score-mode gate.",
    )
    parser.add_argument(
        "--event-class-aux-weight",
        type=float,
        default=0.0,
        help="Weight for the P2 global multi-label event-class auxiliary BCE loss. Disabled at 0.",
    )
    parser.add_argument(
        "--event-class-aux-score-mode",
        default="none",
        choices=["none", "product", "sqrt_product"],
        help="How to combine auxiliary class probabilities with per-class FCOS scores.",
    )
    parser.add_argument(
        "--event-ordinal-aux-weight",
        type=float,
        default=0.0,
        help="Weight for global ordinal scale regression loss. Disabled at 0.",
    )
    parser.add_argument("--score-thresh", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-id", default="run1")
    return parser.parse_args()


def main() -> None:
    train(parse_args())


if __name__ == "__main__":
    main()
