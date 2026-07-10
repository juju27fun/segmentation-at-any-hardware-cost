"""Decoupled class refinement helpers for P2 detector proposals."""

from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Iterable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from P2.p2.bootstrap import ensure_p1_on_path

ensure_p1_on_path()

from detseg.metrics import compute_map1d, decode_fcos_predictions, nms_1d

from P2.p2.dataset import P2MultimodalDataset, p2_collate
from P2.p2.diagnostics import CLASS_NAMES, build_diagnostic_report
from P2.p2.modeling import (
    apply_event_aux_score,
    apply_event_class_aux_score,
    build_model,
    select_channels,
)
from P2.p2.thresholding import class_agnostic_preds


BACKGROUND_CLASS = 3
IGNORE_LABEL = -100


@dataclass(frozen=True)
class MatchResult:
    label: int
    kind: str
    best_iou: float
    gt_class: int | None


def interval_iou(left_a: float, right_a: float, left_b: float, right_b: float) -> float:
    inter = max(0.0, min(float(right_a), float(right_b)) - max(float(left_a), float(left_b)))
    union = max(float(right_a), float(right_b)) - min(float(left_a), float(left_b))
    return inter / union if union > 0.0 else 0.0


def crop_feature_window(
    features: np.ndarray | torch.Tensor,
    left: float,
    right: float,
    *,
    context: float = 1.5,
    crop_len: int = 512,
    min_width: float = 1.0,
) -> tuple[np.ndarray, dict]:
    """Crop a context window around an interval and resample to ``crop_len``."""
    if isinstance(features, torch.Tensor):
        arr = features.detach().cpu().numpy()
    else:
        arr = np.asarray(features)
    if arr.ndim != 2:
        raise ValueError(f"expected features with shape (C, L), got {arr.shape}")
    channels, length = arr.shape
    width = max(float(right) - float(left), float(min_width))
    center = (float(left) + float(right)) / 2.0
    crop_width = max(width * float(context), float(min_width))
    crop_left = center - crop_width / 2.0
    crop_right = center + crop_width / 2.0
    src_left = max(0, int(math.floor(crop_left)))
    src_right = min(length, int(math.ceil(crop_right)))
    raw_width = max(src_right - src_left, 1)
    padded = np.zeros((channels, raw_width), dtype=np.float32)
    if src_right > src_left:
        padded[:, : src_right - src_left] = arr[:, src_left:src_right].astype(np.float32, copy=False)
    left_pad = max(0, int(math.floor(0.0 - crop_left)))
    right_pad = max(0, int(math.ceil(crop_right - float(length))))
    if left_pad or right_pad:
        padded = np.pad(padded, ((0, 0), (left_pad, right_pad)), mode="constant")
    tensor = torch.from_numpy(padded).unsqueeze(0)
    resized = F.interpolate(tensor, size=int(crop_len), mode="linear", align_corners=False)
    meta = {
        "crop_left": float(crop_left),
        "crop_right": float(crop_right),
        "crop_width": float(crop_width),
        "source_left": int(src_left),
        "source_right": int(src_right),
        "left_pad": int(left_pad),
        "right_pad": int(right_pad),
    }
    return resized.squeeze(0).numpy().astype(np.float32, copy=False), meta


def target_rows_to_intervals(target: torch.Tensor, input_length: int) -> list[tuple[int, float, float, float]]:
    rows = []
    for row in target:
        cid = int(row[0].item())
        center = float(row[1].item())
        width = float(row[2].item())
        class_weight = float(row[3].item()) if row.numel() > 3 else 1.0
        left = (center - width / 2.0) * float(input_length)
        right = (center + width / 2.0) * float(input_length)
        rows.append((cid, left, right, class_weight))
    return rows


def match_proposal(
    proposal: tuple[int, float, float, float],
    gt_rows: Iterable[tuple[int, float, float, float]],
    *,
    num_classes: int = 3,
    positive_iou: float = 0.5,
    background_iou: float = 0.1,
) -> MatchResult:
    pred_class, _score, left, right = proposal
    best = (0.0, None, 0.0)
    for cid, gt_left, gt_right, class_weight in gt_rows:
        iou = interval_iou(left, right, gt_left, gt_right)
        if iou > best[0]:
            best = (iou, int(cid), float(class_weight))
    best_iou, gt_class, class_weight = best
    if best_iou >= positive_iou:
        if gt_class is None or class_weight <= 0.0 or not (0 <= gt_class < num_classes):
            return MatchResult(IGNORE_LABEL, "ignored_ambiguous", best_iou, gt_class)
        if int(pred_class) == gt_class:
            return MatchResult(gt_class, "positive", best_iou, gt_class)
        return MatchResult(gt_class, "hard_confusion", best_iou, gt_class)
    if best_iou < background_iou:
        return MatchResult(BACKGROUND_CLASS, "hard_background", best_iou, gt_class)
    return MatchResult(IGNORE_LABEL, "ignored_overlap", best_iou, gt_class)


class P2DCRDataset(Dataset):
    """NPZ-backed DCR crop dataset.

    ``path`` may point at one split file, a directory containing split shards,
    or a glob pattern. Shards are concatenated in memory for now; the build
    path streams to disk so peak memory is still bounded during mining.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        paths = self._resolve_paths(self.path)
        crops = []
        labels = []
        metadata = []
        kinds = []
        for shard in paths:
            with np.load(shard, allow_pickle=False) as data:
                crops.append(data["crops"].astype(np.float32))
                labels.append(data["labels"].astype(np.int64))
                metadata.append(data["metadata"].astype(np.float32))
                kinds.append(data["kinds"].astype("U32"))
        if not crops:
            raise FileNotFoundError(f"no DCR npz files found for {self.path}")
        self.crops = np.concatenate(crops, axis=0)
        self.labels = np.concatenate(labels, axis=0)
        self.metadata = np.concatenate(metadata, axis=0)
        self.kinds = np.concatenate(kinds, axis=0)
        if self.crops.ndim != 3:
            raise ValueError(f"expected crops shape (N, C, L), got {self.crops.shape}")

    @staticmethod
    def _resolve_paths(path: Path) -> list[Path]:
        if path.is_file():
            return [path]
        if path.is_dir():
            direct = sorted(path.glob("*_dcr.npz"))
            shards = sorted(path.glob("*_dcr_*.npz"))
            return direct or shards
        matches = sorted(path.parent.glob(path.name))
        if matches:
            return matches
        if path.name.endswith("_dcr.npz"):
            return sorted(path.parent.glob(f"{path.stem}_*.npz"))
        return []

    def __len__(self) -> int:
        return int(self.labels.shape[0])

    def __getitem__(self, idx: int):
        return (
            torch.from_numpy(self.crops[idx]),
            torch.from_numpy(self.metadata[idx]),
            torch.tensor(int(self.labels[idx]), dtype=torch.long),
            str(self.kinds[idx]),
        )


class P2DCRClassifier(nn.Module):
    """Small temporal classifier with decoupled eventness and class heads."""

    def __init__(
        self,
        in_channels: int,
        num_classes: int = 3,
        crop_len: int = 512,
        metadata_dim: int = 3,
        hidden: int = 128,
        use_metadata: bool = False,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.crop_len = int(crop_len)
        self.metadata_dim = int(metadata_dim)
        self.use_metadata = bool(use_metadata)
        self.encoder = nn.Sequential(
            nn.Conv1d(in_channels, 64, kernel_size=7, padding=3),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
            nn.Conv1d(64, hidden, kernel_size=5, padding=2),
            nn.BatchNorm1d(hidden),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
            nn.Conv1d(hidden, hidden, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1),
        )
        head_in = hidden + (metadata_dim if self.use_metadata else 0)
        self.proj = nn.Sequential(
            nn.LayerNorm(head_in),
            nn.Linear(head_in, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(0.15),
        )
        self.event_head = nn.Linear(hidden, 1)
        self.class_head = nn.Linear(hidden, self.num_classes)

    def forward(self, crops: torch.Tensor, metadata: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        x = self.encoder(crops).squeeze(-1)
        if self.use_metadata:
            if metadata is None:
                metadata = torch.zeros((crops.shape[0], self.metadata_dim), device=crops.device, dtype=crops.dtype)
            x = torch.cat([x, metadata.to(dtype=x.dtype)], dim=1)
        x = self.proj(x)
        return {
            "event_logits": self.event_head(x).squeeze(1),
            "class_logits": self.class_head(x),
        }


def dcr_class_weights(labels: np.ndarray, num_outputs: int = 4) -> torch.Tensor:
    counts = np.bincount(labels[labels >= 0], minlength=num_outputs).astype(np.float64)
    present = counts > 0
    weights = np.ones(num_outputs, dtype=np.float32)
    if present.any():
        mean = counts[present].mean()
        weights[present] = (mean / counts[present]).astype(np.float32)
    return torch.tensor(weights, dtype=torch.float32)


def load_detector_from_run(run: dict, checkpoint_path: Path, device: torch.device):
    data_root = Path(run["dataset"])
    channel_spec = ",".join(run["channels"])
    channel_indices, channel_names = select_channels(data_root, channel_spec)
    dataset = P2MultimodalDataset(data_root, "train", channel_indices=channel_indices)
    sample_features, _targets, _row = dataset[0]
    args = SimpleNamespace(
        backbone=run.get("backbone", "tcn1d"),
        final_stride=int(run.get("final_stride", 32)),
        param_budget=run.get("param_budget"),
        param_budget_tolerance=float(run.get("param_budget_tolerance", 0.25)),
        num_classes=3,
        event_aux_enabled=bool(run.get("event_aux_enabled", False)),
        event_aux_weight=float(run.get("event_aux_weight", 0.0)),
        event_class_aux_enabled=bool(run.get("event_class_aux_enabled", False)),
        event_class_aux_weight=float(run.get("event_class_aux_weight", 0.0)),
        event_ordinal_aux_enabled=bool(run.get("event_ordinal_aux_enabled", False)),
        event_ordinal_aux_weight=float(run.get("event_ordinal_aux_weight", 0.0)),
    )
    model, _budget = build_model(args, int(sample_features.shape[0]), 3, device)
    state = torch.load(checkpoint_path, map_location=device)
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as exc:
        legacy = legacy_architecture_defaults_used(run)
        raise RuntimeError(
            f"failed to load detector checkpoint strictly from {checkpoint_path}; "
            f"legacy_architecture_defaults_used={legacy}"
        ) from exc
    model.eval()
    return model, channel_indices, channel_names


def legacy_architecture_defaults_used(run: dict) -> bool:
    return "final_stride" not in run or "param_budget_tolerance" not in run


def proposal_metadata(pred_class: int, score: float, left: float, right: float, input_length: int) -> np.ndarray:
    return np.asarray(
        [
            float(pred_class) / max(len(CLASS_NAMES) - 1, 1),
            float(score),
            max(float(right) - float(left), 0.0) / max(float(input_length), 1.0),
        ],
        dtype=np.float32,
    )


ExampleCallback = Callable[[np.ndarray, int, np.ndarray, str, dict], None]


def _empty_audit(
    *,
    split: str,
    min_score: float,
    context: float,
    crop_len: int,
    channel_names: list[str],
    include_gt_crops: bool,
) -> dict:
    return {
        "split": split,
        "min_score": float(min_score),
        "context": float(context),
        "crop_len": int(crop_len),
        "channels": channel_names,
        "include_gt_crops": bool(include_gt_crops),
        "counts_by_label": Counter(),
        "counts_by_kind": Counter(),
        "hard_confusions": Counter(),
        "crop_widths": [],
        "ignored": 0,
    }


def _finalize_audit(audit: dict) -> dict:
    widths = np.asarray(audit["crop_widths"], dtype=np.float64)
    audit["crop_width_stats"] = {
        "count": int(widths.size),
        "min": float(widths.min()) if widths.size else None,
        "p50": float(np.quantile(widths, 0.50)) if widths.size else None,
        "p95": float(np.quantile(widths, 0.95)) if widths.size else None,
        "max": float(widths.max()) if widths.size else None,
    }
    audit["counts_by_label"] = dict(audit["counts_by_label"])
    audit["counts_by_kind"] = dict(audit["counts_by_kind"])
    audit["hard_confusions"] = dict(audit["hard_confusions"])
    audit["examples"] = int(sum(audit["counts_by_kind"].values()))
    return audit


def _collect_dcr_split(
    *,
    run: dict,
    checkpoint_path: Path,
    split: str,
    min_score: float,
    batch_size: int,
    context: float,
    crop_len: int,
    max_proposals: int | None = None,
    include_gt_crops: bool = False,
    on_example: ExampleCallback,
) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, channel_indices, channel_names = load_detector_from_run(run, checkpoint_path, device)
    data_root = Path(run["dataset"])
    dataset = P2MultimodalDataset(data_root, split, channel_indices=channel_indices)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=p2_collate)
    input_length = int(dataset[0][0].shape[-1])
    in_channels = int(dataset[0][0].shape[0])
    audit = _empty_audit(
        split=split,
        min_score=min_score,
        context=context,
        crop_len=crop_len,
        channel_names=channel_names,
        include_gt_crops=include_gt_crops,
    )
    audit["input_length"] = input_length
    audit["in_channels"] = in_channels
    audit["legacy_architecture_defaults_used"] = legacy_architecture_defaults_used(run)
    event_aux_score_mode = str(run.get("event_aux_score_mode", "none"))
    event_aux_gate_threshold = float(run.get("event_aux_gate_threshold", 0.5))
    event_class_aux_score_mode = str(run.get("event_class_aux_score_mode", "none"))
    sample_index = 0
    emitted = 0
    with torch.no_grad():
        for features, targets, row_batch in loader:
            features_device = features.to(device)
            out = model(features_device)
            preds = decode_fcos_predictions(
                out,
                strides=tuple(int(s) for s in model.strides),
                input_length=input_length,
                num_classes=3,
                score_thresh=min_score,
            )
            preds = apply_event_aux_score(preds, out, event_aux_score_mode, min_score, event_aux_gate_threshold)
            preds = apply_event_class_aux_score(preds, out, event_class_aux_score_mode, min_score)
            for local_idx, (sample_preds, target, manifest_row) in enumerate(zip(preds, targets, row_batch)):
                gt_rows = target_rows_to_intervals(target, input_length)
                feature_np = features[local_idx].numpy()
                for pred in sample_preds:
                    match = match_proposal(pred, gt_rows)
                    if match.label == IGNORE_LABEL:
                        audit["ignored"] += 1
                        continue
                    pred_class, score, left, right = pred
                    crop, crop_meta = crop_feature_window(
                        feature_np,
                        left,
                        right,
                        context=context,
                        crop_len=crop_len,
                    )
                    meta = proposal_metadata(pred_class, score, left, right, input_length)
                    audit["counts_by_label"][str(match.label)] += 1
                    audit["counts_by_kind"][match.kind] += 1
                    audit["crop_widths"].append(crop_meta["crop_width"])
                    if match.kind == "hard_confusion":
                        audit["hard_confusions"][f"{pred_class}->{match.gt_class}"] += 1
                    row = {
                        "sample_index": sample_index,
                        "sample_id": manifest_row.get("sample_id") or manifest_row.get("feature_path"),
                        "kind": match.kind,
                        "label": match.label,
                        "pred_class": int(pred_class),
                        "detector_score": float(score),
                        "left": float(left),
                        "right": float(right),
                        "best_iou": float(match.best_iou),
                        "gt_class": match.gt_class,
                    }
                    on_example(crop, int(match.label), meta, match.kind, row)
                    emitted += 1
                    if max_proposals is not None and emitted >= max_proposals:
                        break
                if include_gt_crops and (max_proposals is None or emitted < max_proposals):
                    for cid, left, right, class_weight in gt_rows:
                        if class_weight <= 0.0 or not (0 <= cid < 3):
                            continue
                        crop, crop_meta = crop_feature_window(
                            feature_np,
                            left,
                            right,
                            context=context,
                            crop_len=crop_len,
                        )
                        meta = proposal_metadata(cid, 1.0, left, right, input_length)
                        audit["counts_by_label"][str(int(cid))] += 1
                        audit["counts_by_kind"]["gt_positive"] += 1
                        audit["crop_widths"].append(crop_meta["crop_width"])
                        row = {
                            "sample_index": sample_index,
                            "sample_id": manifest_row.get("sample_id") or manifest_row.get("feature_path"),
                            "kind": "gt_positive",
                            "label": int(cid),
                            "pred_class": int(cid),
                            "detector_score": 1.0,
                            "left": float(left),
                            "right": float(right),
                            "best_iou": 1.0,
                            "gt_class": int(cid),
                        }
                        on_example(crop, int(cid), meta, "gt_positive", row)
                        emitted += 1
                        if max_proposals is not None and emitted >= max_proposals:
                            break
                sample_index += 1
                if max_proposals is not None and emitted >= max_proposals:
                    break
            if max_proposals is not None and emitted >= max_proposals:
                break
    return _finalize_audit(audit)


def build_dcr_split(
    *,
    run: dict,
    checkpoint_path: Path,
    split: str,
    min_score: float,
    batch_size: int,
    context: float,
    crop_len: int,
    max_proposals: int | None = None,
    include_gt_crops: bool = False,
) -> dict:
    crops: list[np.ndarray] = []
    labels: list[int] = []
    metadata: list[np.ndarray] = []
    kinds: list[str] = []
    rows_out: list[dict] = []

    def add_example(crop: np.ndarray, label: int, meta: np.ndarray, kind: str, row: dict) -> None:
        crops.append(crop)
        labels.append(label)
        metadata.append(meta)
        kinds.append(kind)
        rows_out.append(row)

    audit = _collect_dcr_split(
        run=run,
        checkpoint_path=checkpoint_path,
        split=split,
        min_score=min_score,
        batch_size=batch_size,
        context=context,
        crop_len=crop_len,
        max_proposals=max_proposals,
        include_gt_crops=include_gt_crops,
        on_example=add_example,
    )
    crop_arr = (
        np.stack(crops).astype(np.float32)
        if crops
        else np.zeros((0, int(audit.get("in_channels", 0)), crop_len), dtype=np.float32)
    )
    return {
        "crops": crop_arr,
        "labels": np.asarray(labels, dtype=np.int64),
        "metadata": np.stack(metadata).astype(np.float32) if metadata else np.zeros((0, 3), dtype=np.float32),
        "kinds": np.asarray(kinds, dtype="U32"),
        "rows": rows_out,
        "audit": audit,
        "input_length": int(audit.get("input_length", 0)),
    }


def save_dcr_split(split_data: dict, output_npz: Path, output_csv: Path | None = None) -> None:
    output_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_npz,
        crops=split_data["crops"],
        labels=split_data["labels"],
        metadata=split_data["metadata"],
        kinds=split_data["kinds"],
    )
    if output_csv is not None:
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        rows = split_data["rows"]
        if rows:
            with output_csv.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)


def write_dcr_split_sharded(
    *,
    run: dict,
    checkpoint_path: Path,
    split: str,
    output_dir: Path,
    min_score: float,
    batch_size: int,
    context: float,
    crop_len: int,
    shard_size: int = 4096,
    max_proposals: int | None = None,
    include_gt_crops: bool = False,
) -> dict:
    """Stream a DCR split to compressed NPZ shards and a CSV audit table."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rows_path = output_dir / f"{split}_dcr_examples.csv"
    rows_file = rows_path.open("w", encoding="utf-8", newline="")
    writer: csv.DictWriter | None = None
    shard_idx = 0
    crops: list[np.ndarray] = []
    labels: list[int] = []
    metadata: list[np.ndarray] = []
    kinds: list[str] = []
    shard_paths: list[str] = []

    def flush() -> None:
        nonlocal shard_idx, crops, labels, metadata, kinds
        if not crops:
            return
        shard_path = output_dir / f"{split}_dcr_{shard_idx:05d}.npz"
        np.savez_compressed(
            shard_path,
            crops=np.stack(crops).astype(np.float32),
            labels=np.asarray(labels, dtype=np.int64),
            metadata=np.stack(metadata).astype(np.float32),
            kinds=np.asarray(kinds, dtype="U32"),
        )
        shard_paths.append(str(shard_path))
        shard_idx += 1
        crops = []
        labels = []
        metadata = []
        kinds = []

    def add_example(crop: np.ndarray, label: int, meta: np.ndarray, kind: str, row: dict) -> None:
        nonlocal writer
        crops.append(crop)
        labels.append(label)
        metadata.append(meta)
        kinds.append(kind)
        if writer is None:
            writer = csv.DictWriter(rows_file, fieldnames=list(row.keys()))
            writer.writeheader()
        writer.writerow(row)
        if len(crops) >= int(shard_size):
            flush()

    try:
        audit = _collect_dcr_split(
            run=run,
            checkpoint_path=checkpoint_path,
            split=split,
            min_score=min_score,
            batch_size=batch_size,
            context=context,
            crop_len=crop_len,
            max_proposals=max_proposals,
            include_gt_crops=include_gt_crops,
            on_example=add_example,
        )
        flush()
    finally:
        rows_file.close()
    audit["shards"] = shard_paths
    audit["shard_size"] = int(shard_size)
    audit["examples_csv"] = str(rows_path)
    return audit


def refine_sample_predictions(
    sample_preds: list[tuple[int, float, float, float]],
    features: np.ndarray,
    classifier: P2DCRClassifier,
    *,
    device: torch.device,
    input_length: int,
    context: float,
    crop_len: int,
    background_threshold: float,
    class_conf_threshold: float,
    class_margin: float,
    fusion_mode: str = "sqrt_product",
    nms_iou: float = 0.5,
) -> tuple[list[tuple[int, float, float, float]], list[dict]]:
    if not sample_preds:
        return [], []
    crops = []
    meta = []
    for pred_class, score, left, right in sample_preds:
        crop, _crop_meta = crop_feature_window(features, left, right, context=context, crop_len=crop_len)
        crops.append(crop)
        meta.append(proposal_metadata(pred_class, score, left, right, input_length))
    crop_tensor = torch.from_numpy(np.stack(crops)).to(device)
    meta_tensor = torch.from_numpy(np.stack(meta)).to(device)
    with torch.no_grad():
        out = classifier(crop_tensor, meta_tensor)
        event_probs = torch.sigmoid(out["event_logits"]).detach().cpu().numpy()
        class_probs_all = out["class_logits"].softmax(dim=1).detach().cpu().numpy()
    refined = []
    decisions = []
    for pred, event_prob, class_probs in zip(sample_preds, event_probs, class_probs_all):
        pred_class, score, left, right = pred
        event_prob = float(event_prob)
        top_class = int(np.argmax(class_probs))
        top_prob = float(class_probs[top_class])
        detector_prob = float(class_probs[int(pred_class)]) if 0 <= int(pred_class) < BACKGROUND_CLASS else 0.0
        sorted_probs = np.sort(class_probs)
        margin = float(sorted_probs[-1] - sorted_probs[-2]) if sorted_probs.size > 1 else top_prob
        action = "keep"
        if event_prob < background_threshold:
            action = "suppress_background"
            decisions.append(
                {
                    "action": action,
                    "event_prob": event_prob,
                    "background_prob": 1.0 - event_prob,
                    "top_class": top_class,
                }
            )
            continue
        new_class = int(pred_class)
        class_prob_for_score = max(detector_prob, 1e-8)
        if (
            top_class != int(pred_class)
            and top_prob >= class_conf_threshold
            and margin >= class_margin
        ):
            new_class = top_class
            class_prob_for_score = max(top_prob, 1e-8)
            action = "reclassify"
        if fusion_mode == "none":
            new_score = float(score)
        elif fusion_mode == "product":
            new_score = float(score) * event_prob * class_prob_for_score
        elif fusion_mode == "sqrt_product":
            new_score = float(score) * math.sqrt(max(event_prob, 1e-8)) * math.sqrt(class_prob_for_score)
        else:
            raise ValueError(f"unsupported fusion mode: {fusion_mode}")
        refined.append((new_class, float(new_score), float(left), float(right)))
        decisions.append(
            {
                "action": action,
                "event_prob": event_prob,
                "background_prob": 1.0 - event_prob,
                "top_class": top_class,
                "top_prob": top_prob,
                "margin": margin,
                "score": float(new_score),
            }
        )
    return per_class_nms(refined, num_classes=BACKGROUND_CLASS, nms_iou=nms_iou), decisions


def per_class_nms(
    preds: list[tuple[int, float, float, float]],
    *,
    num_classes: int = 3,
    nms_iou: float = 0.5,
) -> list[tuple[int, float, float, float]]:
    kept = []
    for cid in range(num_classes):
        rows = [pred for pred in preds if int(pred[0]) == cid]
        if not rows:
            continue
        boxes = torch.tensor([[float(row[2]), float(row[3])] for row in rows], dtype=torch.float32)
        scores = torch.tensor([float(row[1]) for row in rows], dtype=torch.float32)
        keep_idx = nms_1d(boxes, scores, iou_threshold=nms_iou).cpu().tolist()
        kept.extend(rows[idx] for idx in keep_idx)
    kept.sort(key=lambda row: float(row[1]), reverse=True)
    return kept


def collect_refined_predictions(
    *,
    run: dict,
    checkpoint_path: Path,
    dcr_checkpoint: Path,
    split: str,
    min_score: float,
    batch_size: int,
    context: float,
    crop_len: int,
    background_threshold: float,
    class_conf_threshold: float,
    class_margin: float,
    fusion_mode: str,
    nms_iou: float,
) -> tuple[dict, dict]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, channel_indices, channel_names = load_detector_from_run(run, checkpoint_path, device)
    ckpt = torch.load(dcr_checkpoint, map_location=device)
    model_args = ckpt.get("model_args", {})
    classifier = P2DCRClassifier(**model_args).to(device)
    classifier.load_state_dict(ckpt["model_state"])
    classifier.eval()
    data_root = Path(run["dataset"])
    dataset = P2MultimodalDataset(data_root, split, channel_indices=channel_indices)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=p2_collate)
    input_length = int(dataset[0][0].shape[-1])
    preds_all = []
    known_gts = []
    event_gts = []
    background_scores = []
    background_scores_by_class = []
    background_pred_counts = []
    decision_counts = Counter()
    event_aux_score_mode = str(run.get("event_aux_score_mode", "none"))
    event_aux_gate_threshold = float(run.get("event_aux_gate_threshold", 0.5))
    event_class_aux_score_mode = str(run.get("event_class_aux_score_mode", "none"))
    with torch.no_grad():
        for features, targets, _rows in loader:
            out = model(features.to(device))
            preds = decode_fcos_predictions(
                out,
                strides=tuple(int(s) for s in model.strides),
                input_length=input_length,
                num_classes=3,
                score_thresh=min_score,
            )
            preds = apply_event_aux_score(preds, out, event_aux_score_mode, min_score, event_aux_gate_threshold)
            preds = apply_event_class_aux_score(preds, out, event_class_aux_score_mode, min_score)
            for sample_preds, feature, target in zip(preds, features, targets):
                refined, decisions = refine_sample_predictions(
                    sample_preds,
                    feature.numpy(),
                    classifier,
                    device=device,
                    input_length=input_length,
                    context=context,
                    crop_len=crop_len,
                    background_threshold=background_threshold,
                    class_conf_threshold=class_conf_threshold,
                    class_margin=class_margin,
                    fusion_mode=fusion_mode,
                    nms_iou=nms_iou,
                )
                preds_all.append(refined)
                for decision in decisions:
                    decision_counts[str(decision.get("action", "unknown"))] += 1
                known_rows = []
                event_rows = []
                for cid, left, right, _class_weight in target_rows_to_intervals(target, input_length):
                    event_rows.append((0, left, right))
                    if 0 <= cid < 3:
                        known_rows.append((cid, left, right))
                known_gts.append(known_rows)
                event_gts.append(event_rows)
                if not event_rows:
                    scores = [float(pred[1]) for pred in refined]
                    background_scores.append(max(scores) if scores else 0.0)
                    class_scores = []
                    for cid in range(3):
                        values = [float(pred[1]) for pred in refined if int(pred[0]) == cid]
                        class_scores.append(max(values) if values else 0.0)
                    background_scores_by_class.append(class_scores)
                    background_pred_counts.append(len(scores))
    collected = {
        "preds": preds_all,
        "known_gts": known_gts,
        "event_gts": event_gts,
        "background_scores": background_scores,
        "background_scores_by_class": background_scores_by_class,
        "background_pred_counts": background_pred_counts,
        "channels": channel_names,
    }
    known_map = compute_map1d(preds_all, known_gts, num_classes=3, iou_thresholds=(0.5,))
    event_map = compute_map1d(class_agnostic_preds(preds_all), event_gts, num_classes=1, iou_thresholds=(0.5,))
    metadata = {
        "decision_counts": dict(decision_counts),
        "known_mAP@0.5": float(known_map["mAP@0.5"]),
        "event_AP@0.5": float(event_map["mAP@0.5"]),
        "event_threshold": float(background_threshold),
        "legacy_architecture_defaults_used": legacy_architecture_defaults_used(run),
    }
    return collected, metadata


def evaluate_refined_report(
    *,
    run: dict,
    run_tag: str,
    split: str,
    collected: dict,
    threshold: float,
) -> dict:
    return build_diagnostic_report(
        run=run,
        run_tag=run_tag,
        split=split,
        collected=collected,
        threshold=threshold,
        threshold_source="dcr_refined",
    )


def write_json(path: Path, payload: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def aggregate_training_metrics(labels: np.ndarray, preds: np.ndarray, loss: float) -> dict:
    confusion = defaultdict(Counter)
    for target, pred in zip(labels.tolist(), preds.tolist()):
        confusion[str(int(target))][str(int(pred))] += 1
    acc = float(np.mean(labels == preds)) if labels.size else 0.0
    return {
        "loss": float(loss),
        "accuracy": acc,
        "confusion": {key: dict(value) for key, value in confusion.items()},
    }
