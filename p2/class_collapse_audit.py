"""Frozen-checkpoint event and background decomposition for the P2 study."""

from __future__ import annotations

import csv
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable

import numpy as np
import torch
from torch.utils.data import DataLoader

from p2.dataset import P2MultimodalDataset, p2_collate
from p2.background_identity import assert_external_backgrounds_disjoint, resolve_registered_source_roots
from p2.finalization import parse_variant_seed
from p2.modeling import build_model, select_channels
from p2.post_decode_audit import (
    CLASS_NAMES,
    Candidate,
    GroundTruth,
    _target_to_gts,
    decode_fcos_debug,
    iou_1d,
)
from p2.thresholding import P2BackgroundSignalDataset, _load_background_paths


ERROR_CATEGORIES = (
    "matched_correct_class_iou050",
    "matched_wrong_class_iou050",
    "localized_iou010_to_050",
    "below_threshold_correct_candidate",
    "below_threshold_wrong_class_candidate",
    "no_overlap_prediction",
    "no_prediction",
)
FIXED_THRESHOLDS = (0.01, 0.05, 0.10, 0.20)


def parse_audit_variant_seed(run_tag: str) -> tuple[str, int] | None:
    """Recognize final-factorial and retained representation checkpoints."""
    parsed = parse_variant_seed(run_tag)
    if parsed is not None:
        return parsed
    match = re.search(r"abl_c1_raw_hilbert_stft_s(?P<seed>\d+)$", run_tag)
    if match:
        return "raw_hilbert_stft", int(match.group("seed"))
    return None


def resolve_audit_data_root(raw_path: str | Path, repo_root: Path) -> Path:
    """Resolve retained remote run paths through the current workspace cache root."""
    path = Path(raw_path)
    candidates = (
        path,
        repo_root / path,
        repo_root
        / "datasets/interim/segmentation-at-any-hardware-cost"
        / path.name,
    )
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError(
        f"could not resolve P2 audit cache {raw_path!s}; checked "
        + ", ".join(str(candidate) for candidate in candidates)
    )


def is_background_target(target: torch.Tensor) -> bool:
    """FPR applies only to samples with no known or ambiguous event target."""
    return len(target) == 0


def _score(candidate: Candidate, score_field: str) -> float:
    if score_field not in {"aux_score", "raw_score"}:
        raise ValueError(f"unsupported score field: {score_field}")
    return float(getattr(candidate, score_field))


def _ranked(
    gt: GroundTruth,
    candidates: Iterable[Candidate],
    *,
    score_field: str,
    same_class: bool | None = None,
) -> list[tuple[Candidate, float]]:
    rows = []
    for candidate in candidates:
        if same_class is True and candidate.cid != gt.cid:
            continue
        if same_class is False and candidate.cid == gt.cid:
            continue
        rows.append((candidate, iou_1d(gt.left, gt.right, candidate.left, candidate.right)))
    return sorted(
        rows,
        key=lambda row: (-float(row[1]), -_score(row[0], score_field), int(row[0].cid), float(row[0].left)),
    )


def classify_event(
    gt: GroundTruth,
    candidates: Iterable[Candidate],
    threshold: float,
    *,
    score_field: str = "aux_score",
) -> tuple[str, Candidate | None, float]:
    """Assign one exclusive category using the predeclared priority order."""
    candidates = list(candidates)
    if not candidates:
        return "no_prediction", None, 0.0
    above = [candidate for candidate in candidates if _score(candidate, score_field) >= threshold]
    below = [candidate for candidate in candidates if _score(candidate, score_field) < threshold]

    correct = [row for row in _ranked(gt, above, score_field=score_field, same_class=True) if row[1] >= 0.5]
    if correct:
        return "matched_correct_class_iou050", correct[0][0], float(correct[0][1])
    wrong = [row for row in _ranked(gt, above, score_field=score_field, same_class=False) if row[1] >= 0.5]
    if wrong:
        return "matched_wrong_class_iou050", wrong[0][0], float(wrong[0][1])
    localized = [row for row in _ranked(gt, above, score_field=score_field) if 0.1 <= row[1] < 0.5]
    if localized:
        return "localized_iou010_to_050", localized[0][0], float(localized[0][1])
    correct_below = [row for row in _ranked(gt, below, score_field=score_field, same_class=True) if row[1] >= 0.5]
    if correct_below:
        return "below_threshold_correct_candidate", correct_below[0][0], float(correct_below[0][1])
    wrong_below = [row for row in _ranked(gt, below, score_field=score_field, same_class=False) if row[1] >= 0.5]
    if wrong_below:
        return "below_threshold_wrong_class_candidate", wrong_below[0][0], float(wrong_below[0][1])
    return "no_overlap_prediction", None, max(
        (iou_1d(gt.left, gt.right, candidate.left, candidate.right) for candidate in candidates),
        default=0.0,
    )


def event_row(
    gt: GroundTruth,
    candidates: list[Candidate],
    *,
    run_tag: str,
    variant: str,
    seed: int,
    frozen_threshold: float,
    sample_meta: dict[str, Any],
) -> dict[str, Any]:
    category, selected, selected_iou = classify_event(gt, candidates, frozen_threshold)
    raw_category, _raw_selected, _raw_iou = classify_event(
        gt,
        candidates,
        frozen_threshold,
        score_field="raw_score",
    )
    any_ranked = _ranked(gt, candidates, score_field="aux_score")
    correct_ranked = _ranked(gt, candidates, score_field="aux_score", same_class=True)
    wrong_ranked = _ranked(gt, candidates, score_field="aux_score", same_class=False)
    per_class_aux = [max((candidate.aux_score for candidate in candidates if candidate.cid == cid), default=0.0) for cid in range(3)]
    per_class_raw = [max((candidate.raw_score for candidate in candidates if candidate.cid == cid), default=0.0) for cid in range(3)]
    per_class_counts = [sum(candidate.cid == cid for candidate in candidates) for cid in range(3)]
    event_prob = next((candidate.event_prob for candidate in candidates if candidate.event_prob is not None), None)
    display = selected or (any_ranked[0][0] if any_ranked else None)
    display_iou = selected_iou if selected is not None else (float(any_ranked[0][1]) if any_ranked else 0.0)
    row: dict[str, Any] = {
        "run_tag": run_tag,
        "variant": variant,
        "seed": seed,
        "sample_index": gt.sample_index,
        "sample_id": gt.sample_id,
        "split": gt.split,
        "source_kind": sample_meta.get("source_kind"),
        "feature_path": sample_meta.get("feature_path"),
        "class_id": gt.cid,
        "class_name": gt.class_name,
        "gt_left": gt.left,
        "gt_right": gt.right,
        "gt_width": gt.width,
        "duration_label": gt.duration_label,
        "snr": gt.snr,
        "frozen_threshold": frozen_threshold,
        "error_category": category,
        "raw_score_category": raw_category,
        "prediction_count_low_score": len(candidates),
        "class_0_prediction_count_low_score": per_class_counts[0],
        "class_1_prediction_count_low_score": per_class_counts[1],
        "class_2_prediction_count_low_score": per_class_counts[2],
        "best_any_iou": float(any_ranked[0][1]) if any_ranked else 0.0,
        "best_correct_class_iou": float(correct_ranked[0][1]) if correct_ranked else 0.0,
        "max_correct_class_score": max((candidate.aux_score for candidate, iou in correct_ranked if iou >= 0.5), default=0.0),
        "max_incorrect_class_score": max((candidate.aux_score for candidate, iou in wrong_ranked if iou >= 0.5), default=0.0),
        "max_correct_class_raw_score": max((candidate.raw_score for candidate, iou in correct_ranked if iou >= 0.5), default=0.0),
        "max_incorrect_class_raw_score": max((candidate.raw_score for candidate, iou in wrong_ranked if iou >= 0.5), default=0.0),
        "class_0_max_score": per_class_aux[0],
        "class_1_max_score": per_class_aux[1],
        "class_2_max_score": per_class_aux[2],
        "class_0_max_raw_score": per_class_raw[0],
        "class_1_max_raw_score": per_class_raw[1],
        "class_2_max_raw_score": per_class_raw[2],
        "event_probability": event_prob,
        "event_detected_iou050": any(iou >= 0.5 and candidate.aux_score >= frozen_threshold for candidate, iou in any_ranked),
        "correct_class_detected_iou050": category == "matched_correct_class_iou050",
        "selected_pred_class_id": display.cid if display else None,
        "selected_pred_class_name": CLASS_NAMES[display.cid] if display else None,
        "selected_pred_score": display.aux_score if display else None,
        "selected_pred_raw_score": display.raw_score if display else None,
        "selected_pred_left": display.left if display else None,
        "selected_pred_right": display.right if display else None,
        "selected_pred_iou": display_iou,
    }
    for threshold in FIXED_THRESHOLDS:
        key = f"t{int(round(threshold * 100)):03d}"
        fixed_category, _, _ = classify_event(gt, candidates, threshold)
        row[f"category_{key}"] = fixed_category
        row[f"class_recalled_{key}"] = fixed_category == "matched_correct_class_iou050"
        row[f"event_recalled_{key}"] = fixed_category in {
            "matched_correct_class_iou050",
            "matched_wrong_class_iou050",
        }
    return row


def _model_args(run: dict[str, Any]) -> SimpleNamespace:
    return SimpleNamespace(
        backbone=run.get("backbone", "tcn1d"),
        final_stride=int(run.get("final_stride", 32)),
        param_budget=run.get("param_budget"),
        param_budget_tolerance=float(run.get("param_budget_tolerance", 0.25)),
        event_aux_enabled=bool(run.get("event_aux_enabled", False)),
        event_aux_weight=float(run.get("event_aux_weight", 0.0)),
        event_class_aux_enabled=bool(run.get("event_class_aux_enabled", False)),
        event_class_aux_weight=float(run.get("event_class_aux_weight", 0.0)),
        event_ordinal_aux_enabled=bool(run.get("event_ordinal_aux_enabled", False)),
        event_ordinal_aux_weight=float(run.get("event_ordinal_aux_weight", 0.0)),
    )


def _background_row(
    *,
    run_tag: str,
    variant: str,
    seed: int,
    meta: dict[str, Any],
    candidates: list[Candidate],
    population: str,
    category: str,
    frozen_threshold: float,
) -> dict[str, Any]:
    per_aux = [max((candidate.aux_score for candidate in candidates if candidate.cid == cid), default=0.0) for cid in range(3)]
    per_raw = [max((candidate.raw_score for candidate in candidates if candidate.cid == cid), default=0.0) for cid in range(3)]
    event_prob = next((candidate.event_prob for candidate in candidates if candidate.event_prob is not None), None)
    selected = max(candidates, key=lambda candidate: (candidate.aux_score, -candidate.cid), default=None)
    return {
        "run_tag": run_tag,
        "variant": variant,
        "seed": seed,
        "sample_id": meta.get("id") or Path(str(meta.get("source_path") or "unknown")).stem,
        "source_kind": meta.get("source_kind"),
        "population": population,
        "background_category": category,
        "max_score": max(per_aux),
        "max_raw_score": max(per_raw),
        "class_0_max_score": per_aux[0],
        "class_1_max_score": per_aux[1],
        "class_2_max_score": per_aux[2],
        "class_0_max_raw_score": per_raw[0],
        "class_1_max_raw_score": per_raw[1],
        "class_2_max_raw_score": per_raw[2],
        "event_probability": event_prob,
        "frozen_threshold": frozen_threshold,
        "false_positive": max(per_aux) >= frozen_threshold,
        "prediction_count_low_score": len(candidates),
        "selected_pred_class_id": selected.cid if selected else None,
        "selected_pred_class_name": CLASS_NAMES[selected.cid] if selected else None,
        "selected_pred_score": selected.aux_score if selected else None,
        "selected_pred_raw_score": selected.raw_score if selected else None,
        "selected_pred_left": selected.left if selected else None,
        "selected_pred_right": selected.right if selected else None,
    }


def audit_checkpoint(
    *,
    run: dict[str, Any],
    checkpoint: Path,
    frozen_threshold: float,
    external_manifest: Path | None,
    repo_root: Path,
    low_score: float = 0.01,
    batch_size: int = 32,
    nms_iou: float = 0.5,
    topk_per_level: int = 200,
    max_per_signal: int = 100,
) -> dict[str, Any]:
    parsed = parse_audit_variant_seed(str(run["run_tag"]))
    if parsed is None:
        raise ValueError(f"unrecognized final run tag: {run['run_tag']}")
    variant, seed = parsed
    data_root = resolve_audit_data_root(str(run["dataset"]), repo_root)
    channel_indices, channels = select_channels(data_root, ",".join(run["channels"]))
    dataset = P2MultimodalDataset(data_root, "test", channel_indices=channel_indices)
    sample_features, _, _ = dataset[0]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = build_model(_model_args(run), int(sample_features.shape[0]), 3, device)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True), strict=True)
    model.eval()
    input_length = int(sample_features.shape[-1])
    event_mode = str(run.get("event_aux_score_mode", "none"))
    event_gate = float(run.get("event_aux_gate_threshold", 0.5))
    event_rows: list[dict[str, Any]] = []
    event_sample_rows: list[dict[str, Any]] = []
    background_rows: list[dict[str, Any]] = []

    def decode_batch(features: torch.Tensor) -> tuple[list[dict[str, list[Candidate]]], list[float | None]]:
        out = model(features.to(device))
        event_probs: list[float | None] = (
            [float(value) for value in torch.sigmoid(out["event_logits"]).detach().cpu().tolist()]
            if "event_logits" in out
            else [None] * int(features.shape[0])
        )
        decoded = decode_fcos_debug(
            out,
            strides=tuple(int(value) for value in model.strides),
            input_length=input_length,
            num_classes=3,
            low_score=low_score,
            nms_iou=nms_iou,
            topk_per_level=topk_per_level,
            max_per_signal=max_per_signal,
            event_aux_score_mode=event_mode,
            event_aux_gate_threshold=event_gate,
        )
        return decoded, event_probs

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=p2_collate)
    sample_offset = 0
    with torch.no_grad():
        for features, targets, metas in loader:
            decoded, event_probs = decode_batch(features)
            for batch_index, (target, meta, stages, event_prob) in enumerate(
                zip(targets, metas, decoded, event_probs)
            ):
                sample_index = sample_offset + batch_index
                sample_id = str(meta.get("id") or Path(str(meta.get("feature_path") or sample_index)).stem)
                gts = _target_to_gts(target, input_length, sample_index, sample_id, "test", meta, (1000.0, 1500.0, 2000.0))
                candidates = stages["post_aux"]
                if len(target) or event_prob is not None:
                    known_event = any(0 <= int(row[0].item()) < 3 for row in target)
                    event_sample_rows.append(
                        {
                            "run_tag": str(run["run_tag"]),
                            "variant": variant,
                            "seed": seed,
                            "sample_id": sample_id,
                            "source_kind": meta.get("source_kind"),
                            "has_event": len(target) > 0,
                            "has_known_event": known_event,
                            "unclear_only": len(target) > 0 and not known_event,
                            "event_probability": event_prob,
                            "strict_content_disjoint_background": False,
                        }
                    )
                for gt in gts:
                    event_rows.append(
                        event_row(
                            gt,
                            candidates,
                            run_tag=str(run["run_tag"]),
                            variant=variant,
                            seed=seed,
                            frozen_threshold=frozen_threshold,
                            sample_meta=meta,
                        )
                    )
                # Ambiguous-only samples have no known-class GT but remain event
                # samples for FPR accounting because their interval is retained.
                if is_background_target(target):
                    background_rows.append(
                        _background_row(
                            run_tag=str(run["run_tag"]),
                            variant=variant,
                            seed=seed,
                            meta=meta,
                            candidates=candidates,
                            population="standard",
                            category=str(meta.get("source_kind") or "unlabeled_particle"),
                            frozen_threshold=frozen_threshold,
                        )
                    )
            sample_offset += len(targets)

        external_paths = _load_background_paths(external_manifest, "test", repo_root)
        if external_paths:
            source_root, noise_root = resolve_registered_source_roots(data_root, repo_root)
            assert_external_backgrounds_disjoint(data_root, source_root, noise_root, external_paths)
        if external_manifest is not None:
            manifest_rows = csv.DictReader(external_manifest.open("r", encoding="utf-8", newline=""))
        else:
            manifest_rows = []
        manifest_by_name = {
            Path(row.get("source_path") or row.get("signal_path") or row.get("path") or "").name: row
            for row in manifest_rows
            if row.get("split") == "test" and row.get("source_kind") == "background"
        }
        external = P2BackgroundSignalDataset(external_paths, data_root=data_root, channel_indices=channel_indices)
        external_loader = DataLoader(external, batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=p2_collate)
        for features, _targets, metas in external_loader:
            decoded = decode_batch(features)
            for meta, stages in zip(metas, decoded):
                source_name = Path(str(meta.get("source_path"))).name
                manifest_row = manifest_by_name.get(source_name, {})
                merged = {**meta, "id": manifest_row.get("sample_id") or Path(source_name).stem}
                background_rows.append(
                    _background_row(
                        run_tag=str(run["run_tag"]),
                        variant=variant,
                        seed=seed,
                        meta=merged,
                        candidates=stages["post_aux"],
                        population="external",
                        category=str(manifest_row.get("category") or "unknown"),
                        frozen_threshold=frozen_threshold,
                    )
                )
    return {
        "schema_version": 1,
        "run_tag": run["run_tag"],
        "variant": variant,
        "seed": seed,
        "frozen_threshold": frozen_threshold,
        "low_score": low_score,
        "event_aux_score_mode": event_mode,
        "channels": channels,
        "event_rows": event_rows,
        "event_sample_rows": event_sample_rows,
        "background_rows": background_rows,
        "external_backgrounds_included": bool(external_paths),
    }


def _quantiles(values: Iterable[float]) -> dict[str, float | int | None]:
    array = np.asarray(list(values), dtype=np.float64)
    if not array.size:
        return {"n": 0, "min": None, "p25": None, "p50": None, "p75": None, "p90": None, "p95": None, "max": None}
    return {
        "n": int(array.size),
        "min": float(np.min(array)),
        "p25": float(np.quantile(array, 0.25)),
        "p50": float(np.quantile(array, 0.50)),
        "p75": float(np.quantile(array, 0.75)),
        "p90": float(np.quantile(array, 0.90)),
        "p95": float(np.quantile(array, 0.95)),
        "max": float(np.max(array)),
    }


def summarize_audits(
    reports: list[dict[str, Any]], *, expected_runs: int = 12
) -> dict[str, Any]:
    event_rows = [row for report in reports for row in report["event_rows"]]
    event_sample_rows = [row for report in reports for row in report.get("event_sample_rows", [])]
    background_rows = [row for report in reports for row in report["background_rows"]]
    run_summaries = []
    threshold_rows = []
    score_quantiles = []
    event_vs_class = []
    for report in reports:
        rows = report["event_rows"]
        counts = Counter(row["error_category"] for row in rows)
        by_class = {name: Counter(row["error_category"] for row in rows if row["class_name"] == name) for name in CLASS_NAMES}
        run_summaries.append(
            {
                "run_tag": report["run_tag"],
                "variant": report["variant"],
                "seed": report["seed"],
                "frozen_threshold": report["frozen_threshold"],
                "n_gt": len(rows),
                **{category: int(counts[category]) for category in ERROR_CATEGORIES},
            }
        )
        for class_name in CLASS_NAMES:
            class_rows = [row for row in rows if row["class_name"] == class_name]
            for threshold in (*FIXED_THRESHOLDS, report["frozen_threshold"]):
                if threshold == report["frozen_threshold"]:
                    categories = [row["error_category"] for row in class_rows]
                    label = "frozen"
                else:
                    key = f"category_t{int(round(threshold * 100)):03d}"
                    categories = [row[key] for row in class_rows]
                    label = f"{threshold:.2f}"
                threshold_rows.append(
                    {
                        "run_tag": report["run_tag"],
                        "variant": report["variant"],
                        "seed": report["seed"],
                        "class_name": class_name,
                        "threshold_label": label,
                        "threshold": threshold,
                        "n_gt": len(class_rows),
                        "correct_class_candidate_coverage": sum(item == "matched_correct_class_iou050" for item in categories) / len(class_rows) if class_rows else None,
                        "any_class_candidate_coverage": sum(item in {"matched_correct_class_iou050", "matched_wrong_class_iou050"} for item in categories) / len(class_rows) if class_rows else None,
                    }
                )
            score_quantiles.append(
                {
                    "run_tag": report["run_tag"],
                    "variant": report["variant"],
                    "seed": report["seed"],
                    "class_name": class_name,
                    **{f"correct_{key}": value for key, value in _quantiles(row["max_correct_class_score"] for row in class_rows).items()},
                    **{f"competing_{key}": value for key, value in _quantiles(row["max_incorrect_class_score"] for row in class_rows).items()},
                }
            )
            event_vs_class.append(
                {
                    "run_tag": report["run_tag"],
                    "variant": report["variant"],
                    "seed": report["seed"],
                    "class_name": class_name,
                    "n_gt": len(class_rows),
                    "event_detected": sum(bool(row["event_detected_iou050"]) for row in class_rows),
                    "correct_class_detected": sum(bool(row["correct_class_detected_iou050"]) for row in class_rows),
                }
            )
    variant_summaries = []
    for variant in sorted({report["variant"] for report in reports}):
        rows = [row for row in event_rows if row["variant"] == variant]
        counts = Counter(row["error_category"] for row in rows)
        variant_summaries.append({"variant": variant, "n_gt": len(rows), **{category: int(counts[category]) for category in ERROR_CATEGORIES}})
    background_quantiles = []
    for (run_tag, population, category), rows in _group(background_rows, ("run_tag", "population", "background_category")).items():
        background_quantiles.append(
            {
                "run_tag": run_tag,
                "population": population,
                "background_category": category,
                "false_positives": sum(bool(row["false_positive"]) for row in rows),
                **_quantiles(row["max_score"] for row in rows),
            }
        )
    return {
        "status": "pass" if len(reports) == expected_runs and all(
            len(report["event_rows"]) == 383
            and len(report["background_rows"]) == (730 if report.get("external_backgrounds_included") else 425)
            for report in reports
        ) else "fail",
        "expected_runs": expected_runs,
        "reports": len(reports),
        "event_rows": event_rows,
        "event_sample_rows": event_sample_rows,
        "background_rows": background_rows,
        "run_summaries": run_summaries,
        "variant_summaries": variant_summaries,
        "threshold_rows": threshold_rows,
        "score_quantiles": score_quantiles,
        "background_quantiles": background_quantiles,
        "event_vs_class": event_vs_class,
    }


def _group(rows: list[dict[str, Any]], keys: tuple[str, ...]) -> dict[tuple[Any, ...], list[dict[str, Any]]]:
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[tuple(row[key] for key in keys)].append(row)
    return grouped


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(rows[0])
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value
