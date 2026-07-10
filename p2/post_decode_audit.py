"""Post-decode failure audit helpers for P2 FCOS detectors."""

from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from P2.p2.bootstrap import ensure_p1_on_path

ensure_p1_on_path()

from detseg.metrics.decode import nms_1d
from P2.p2.dataset import P2MultimodalDataset, p2_collate
from P2.p2.modeling import build_model, select_channels


CLASS_NAMES = ("2um", "4um", "10um")
REASONS = (
    "matched_at_operating_threshold",
    "candidate_below_threshold",
    "candidate_low_event_aux_score",
    "localization_iou_below_0.5",
    "class_confusion",
    "removed_by_nms_or_topk",
    "no_near_candidate",
)


@dataclass(frozen=True)
class Candidate:
    cid: int
    raw_score: float
    aux_score: float
    left: float
    right: float
    level: int
    point_index: int
    stage: str
    event_prob: float | None = None
    removal_stage: str | None = None


@dataclass(frozen=True)
class GroundTruth:
    cid: int
    left: float
    right: float
    class_name: str
    duration_label: str
    width: float
    sample_index: int
    sample_id: str
    split: str
    snr: float | None = None


def iou_1d(left_a: float, right_a: float, left_b: float, right_b: float) -> float:
    inter = max(0.0, min(right_a, right_b) - max(left_a, left_b))
    union = max(right_a, right_b) - min(left_a, left_b)
    return inter / union if union > 0 else 0.0


def duration_label(width: float, edges: tuple[float, float, float] = (1000.0, 1500.0, 2000.0)) -> str:
    labels = ("short", "medium", "long", "very_long")
    for idx, edge in enumerate(edges):
        if float(width) < float(edge):
            return labels[idx]
    return labels[-1]


def classify_gt_failure(
    gt: GroundTruth,
    *,
    final_candidates: list[Candidate],
    post_aux_candidates: list[Candidate],
    post_nms_candidates: list[Candidate],
    pre_nms_candidates: list[Candidate],
    pre_topk_candidates: list[Candidate],
    threshold: float,
) -> dict[str, Any]:
    """Classify why one GT did or did not survive to the operating point."""
    final_same = _best_candidate(gt, final_candidates, same_class=True)
    if final_same and final_same["iou"] >= 0.5:
        return _row(gt, "matched_at_operating_threshold", threshold, final_same)

    final_any = _best_candidate(gt, final_candidates, same_class=False)
    if final_any and final_any["iou"] >= 0.5:
        return _row(gt, "class_confusion", threshold, final_any)

    post_aux_same = _best_candidate(gt, post_aux_candidates, same_class=True)
    if post_aux_same and post_aux_same["iou"] >= 0.5:
        cand = post_aux_same["candidate"]
        reason = (
            "candidate_low_event_aux_score"
            if cand.raw_score >= threshold and cand.aux_score < threshold
            else "candidate_below_threshold"
        )
        return _row(gt, reason, threshold, post_aux_same)

    post_nms_same = _best_candidate(gt, post_nms_candidates, same_class=True)
    if post_nms_same and post_nms_same["iou"] >= 0.5:
        return _row(gt, "candidate_below_threshold", threshold, post_nms_same)

    pre_nms_same = _best_candidate(gt, pre_nms_candidates, same_class=True)
    if pre_nms_same and pre_nms_same["iou"] >= 0.5:
        return _row(gt, "removed_by_nms_or_topk", threshold, pre_nms_same)

    pre_topk_same = _best_candidate(gt, pre_topk_candidates, same_class=True)
    if pre_topk_same and pre_topk_same["iou"] >= 0.5:
        cand = pre_topk_same["candidate"]
        pre_topk_same["candidate"] = Candidate(
            cid=cand.cid,
            raw_score=cand.raw_score,
            aux_score=cand.aux_score,
            left=cand.left,
            right=cand.right,
            level=cand.level,
            point_index=cand.point_index,
            stage=cand.stage,
            event_prob=cand.event_prob,
            removal_stage="topk",
        )
        return _row(gt, "removed_by_nms_or_topk", threshold, pre_topk_same)

    near_same = _best_candidate(gt, post_aux_candidates, same_class=True)
    near_any = _best_candidate(gt, post_aux_candidates, same_class=False)
    near = max(
        [item for item in (near_same, near_any) if item is not None],
        key=lambda item: float(item["iou"]),
        default=None,
    )
    if near and near["iou"] >= 0.1:
        reason = "class_confusion" if near["candidate"].cid != gt.cid else "localization_iou_below_0.5"
        return _row(gt, reason, threshold, near)

    return _row(gt, "no_near_candidate", threshold, None)


def audit_run(
    *,
    run: dict,
    checkpoint_path: Path,
    split: str,
    threshold: float,
    low_score: float,
    batch_size: int,
    nms_iou: float,
    topk_per_level: int,
    max_per_signal: int,
    event_aux_score_mode_override: str | None = None,
    event_aux_gate_threshold_override: float | None = None,
    duration_edges: tuple[float, float, float] = (1000.0, 1500.0, 2000.0),
) -> dict[str, Any]:
    """Run post-decode failure attribution on one trained run."""
    data_root = Path(run["dataset"])
    channel_spec = ",".join(run["channels"])
    channel_indices, channel_names = select_channels(data_root, channel_spec)
    dataset = P2MultimodalDataset(data_root, split, channel_indices=channel_indices)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=p2_collate)
    sample_features, _sample_targets, _row = dataset[0]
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
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()
    input_length = int(sample_features.shape[-1])
    event_aux_score_mode = event_aux_score_mode_override or str(run.get("event_aux_score_mode", "none"))
    event_aux_gate_threshold = (
        float(event_aux_gate_threshold_override)
        if event_aux_gate_threshold_override is not None
        else float(run.get("event_aux_gate_threshold", 0.5))
    )
    case_rows: list[dict[str, Any]] = []
    sample_offset = 0
    with torch.no_grad():
        for features, targets, rows in loader:
            features = features.to(device)
            out = model(features)
            decoded = decode_fcos_debug(
                out,
                strides=tuple(int(s) for s in model.strides),
                input_length=input_length,
                num_classes=3,
                low_score=low_score,
                nms_iou=nms_iou,
                topk_per_level=topk_per_level,
                max_per_signal=max_per_signal,
                event_aux_score_mode=event_aux_score_mode,
                event_aux_gate_threshold=event_aux_gate_threshold,
            )
            for batch_idx, target in enumerate(targets):
                sample_index = sample_offset + batch_idx
                row_meta = rows[batch_idx] if batch_idx < len(rows) else {}
                sample_id = str(
                    row_meta.get("sample_id")
                    or row_meta.get("feature_path")
                    or row_meta.get("label_path")
                    or sample_index
                )
                gts = _target_to_gts(target, input_length, sample_index, sample_id, split, row_meta, duration_edges)
                stages = decoded[batch_idx]
                final_candidates = [
                    cand for cand in stages["post_aux"]
                    if cand.aux_score >= threshold
                ]
                for gt in gts:
                    case_rows.append(
                        classify_gt_failure(
                            gt,
                            final_candidates=final_candidates,
                            post_aux_candidates=stages["post_aux"],
                            post_nms_candidates=stages["post_nms"],
                            pre_nms_candidates=stages["pre_nms"],
                            pre_topk_candidates=stages["pre_topk"],
                            threshold=threshold,
                        )
                    )
            sample_offset += len(targets)
    return build_summary(
        run=run,
        split=split,
        threshold=threshold,
        low_score=low_score,
        nms_iou=nms_iou,
        topk_per_level=topk_per_level,
        max_per_signal=max_per_signal,
        event_aux_score_mode=event_aux_score_mode,
        event_aux_gate_threshold=event_aux_gate_threshold,
        channels=channel_names,
        case_rows=case_rows,
    )


def decode_fcos_debug(
    head_out: dict,
    *,
    strides: tuple[int, ...],
    input_length: int,
    num_classes: int,
    low_score: float,
    nms_iou: float,
    topk_per_level: int,
    max_per_signal: int,
    event_aux_score_mode: str,
    event_aux_gate_threshold: float,
) -> list[dict[str, list[Candidate]]]:
    """Decode FCOS outputs and retain intermediate candidates for attribution."""
    cls_logits = head_out["cls_logits"]
    bbox_preds = head_out["bbox_preds"]
    ctr_preds = head_out["centernesses"]
    if not cls_logits:
        return []
    device = cls_logits[0].device
    batch_size = int(cls_logits[0].shape[0])
    pre_topk: list[list[Candidate]] = [[] for _ in range(batch_size)]
    pre_nms: list[list[Candidate]] = [[] for _ in range(batch_size)]

    for lvl, stride in enumerate(strides):
        cls_lvl = torch.sigmoid(cls_logits[lvl])
        reg_lvl = bbox_preds[lvl]
        ctr_lvl = torch.sigmoid(ctr_preds[lvl]).squeeze(1)
        _b, _nc, length = cls_lvl.shape
        coords = (torch.arange(length, device=device, dtype=torch.float32) + 0.5) * float(stride)
        score = torch.sqrt((cls_lvl * ctr_lvl.unsqueeze(1)).clamp(min=0.0))
        for batch_idx in range(batch_size):
            cls_score, cls_id = score[batch_idx].max(dim=0)
            mask = cls_score > low_score
            if not mask.any():
                continue
            all_idx = torch.nonzero(mask, as_tuple=False).flatten()
            chosen_idx = all_idx
            if int(all_idx.numel()) > topk_per_level:
                chosen_idx = torch.topk(cls_score, k=topk_per_level).indices
            _append_candidates(
                pre_topk[batch_idx],
                cls_score,
                cls_id,
                reg_lvl[batch_idx],
                coords,
                all_idx,
                lvl,
                "pre_topk",
                input_length,
            )
            _append_candidates(
                pre_nms[batch_idx],
                cls_score,
                cls_id,
                reg_lvl[batch_idx],
                coords,
                chosen_idx,
                lvl,
                "pre_nms",
                input_length,
            )

    event_probs = None
    if "event_logits" in head_out:
        event_probs = torch.sigmoid(head_out["event_logits"]).detach().cpu().tolist()
    out: list[dict[str, list[Candidate]]] = []
    for batch_idx in range(batch_size):
        post_nms = _per_class_nms(pre_nms[batch_idx], nms_iou, max_per_signal)
        event_prob = float(event_probs[batch_idx]) if event_probs is not None else None
        post_aux = [
            _with_aux_score(cand, event_aux_score_mode, event_prob, event_aux_gate_threshold)
            for cand in post_nms
        ]
        out.append(
            {
                "pre_topk": pre_topk[batch_idx],
                "pre_nms": pre_nms[batch_idx],
                "post_nms": post_nms,
                "post_aux": post_aux,
            }
        )
    return out


def build_summary(
    *,
    run: dict,
    split: str,
    threshold: float,
    low_score: float,
    nms_iou: float,
    topk_per_level: int,
    max_per_signal: int,
    event_aux_score_mode: str,
    event_aux_gate_threshold: float,
    channels: list[str],
    case_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    by_reason = Counter(row["reason"] for row in case_rows)
    by_duration = _group_counts(case_rows, "duration_label")
    by_class = _group_counts(case_rows, "class_name")
    by_snr = _snr_counts(case_rows)
    matched = by_reason.get("matched_at_operating_threshold", 0)
    total = len(case_rows)
    return _json_safe(
        {
            "run_tag": run.get("run_tag"),
            "dataset": run.get("dataset"),
            "split": split,
            "threshold": float(threshold),
            "low_score": float(low_score),
            "nms_iou": float(nms_iou),
            "topk_per_level": int(topk_per_level),
            "max_per_signal": int(max_per_signal),
            "event_aux_score_mode": event_aux_score_mode,
            "event_aux_gate_threshold": float(event_aux_gate_threshold),
            "channels": channels,
            "n_gt": total,
            "matched": matched,
            "missed": total - matched,
            "recall_at_operating_threshold": matched / total if total else None,
            "reason_counts": {reason: int(by_reason.get(reason, 0)) for reason in REASONS},
            "by_duration": by_duration,
            "by_class": by_class,
            "by_snr": by_snr,
            "cases": case_rows,
        }
    )


def write_audit_artifacts(report: dict[str, Any], output_dir: Path, suffix: str = "") -> dict[str, str]:
    audit_dir = output_dir / "post_decode_audit"
    audit_dir.mkdir(parents=True, exist_ok=True)
    run_tag = str(report["run_tag"])
    split = str(report["split"])
    suffix = f"_{suffix}" if suffix and not suffix.startswith("_") else suffix
    stem = f"post_decode_{run_tag}_{split}{suffix}"
    json_path = audit_dir / f"{stem}.json"
    csv_path = audit_dir / f"{stem}_cases.csv"
    md_path = audit_dir / f"{stem}.md"
    json_path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    _write_cases_csv(csv_path, report["cases"])
    _write_markdown(md_path, report)
    return {"json": str(json_path), "csv": str(csv_path), "markdown": str(md_path)}


def _append_candidates(
    out: list[Candidate],
    cls_score: torch.Tensor,
    cls_id: torch.Tensor,
    reg_b: torch.Tensor,
    coords: torch.Tensor,
    idx: torch.Tensor,
    level: int,
    stage: str,
    input_length: int,
) -> None:
    l_dist = reg_b[0, idx]
    r_dist = reg_b[1, idx]
    pts = coords[idx]
    left = (pts - l_dist).clamp(min=0.0, max=float(input_length))
    right = (pts + r_dist).clamp(min=0.0, max=float(input_length))
    for point_idx, cid, score, lft, rgt in zip(
        idx.tolist(),
        cls_id[idx].tolist(),
        cls_score[idx].tolist(),
        left.tolist(),
        right.tolist(),
    ):
        out.append(
            Candidate(
                cid=int(cid),
                raw_score=float(score),
                aux_score=float(score),
                left=float(lft),
                right=float(rgt),
                level=int(level),
                point_index=int(point_idx),
                stage=stage,
            )
        )


def _per_class_nms(candidates: list[Candidate], nms_iou: float, max_per_signal: int) -> list[Candidate]:
    kept: list[Candidate] = []
    by_class: dict[int, list[Candidate]] = defaultdict(list)
    for cand in candidates:
        by_class[cand.cid].append(cand)
    for class_candidates in by_class.values():
        boxes = torch.tensor([[cand.left, cand.right] for cand in class_candidates], dtype=torch.float32)
        scores = torch.tensor([cand.raw_score for cand in class_candidates], dtype=torch.float32)
        keep_idx = nms_1d(boxes, scores, iou_threshold=nms_iou).cpu().tolist()
        kept.extend(
            Candidate(
                cid=class_candidates[idx].cid,
                raw_score=class_candidates[idx].raw_score,
                aux_score=class_candidates[idx].aux_score,
                left=class_candidates[idx].left,
                right=class_candidates[idx].right,
                level=class_candidates[idx].level,
                point_index=class_candidates[idx].point_index,
                stage="post_nms",
            )
            for idx in keep_idx
        )
    kept.sort(key=lambda cand: cand.raw_score, reverse=True)
    return kept[:max_per_signal] if max_per_signal else kept


def _with_aux_score(
    cand: Candidate,
    mode: str,
    event_prob: float | None,
    gate_threshold: float,
) -> Candidate:
    score = cand.raw_score
    if mode != "none" and event_prob is not None:
        if mode == "product":
            score = cand.raw_score * event_prob
        elif mode == "sqrt_product":
            score = cand.raw_score * event_prob**0.5
        elif mode == "gate":
            score = cand.raw_score if event_prob >= gate_threshold else 0.0
        else:
            raise ValueError(f"unsupported event aux score mode: {mode}")
    return Candidate(
        cid=cand.cid,
        raw_score=cand.raw_score,
        aux_score=float(score),
        left=cand.left,
        right=cand.right,
        level=cand.level,
        point_index=cand.point_index,
        stage="post_aux",
        event_prob=event_prob,
    )


def _target_to_gts(
    target: torch.Tensor,
    input_length: int,
    sample_index: int,
    sample_id: str,
    split: str,
    row_meta: dict,
    duration_edges: tuple[float, float, float],
) -> list[GroundTruth]:
    gts = []
    snr = _extract_snr(row_meta)
    for row in target:
        cid = int(row[0].item())
        if not (0 <= cid < len(CLASS_NAMES)):
            continue
        center = float(row[1].item())
        width_norm = float(row[2].item())
        left = (center - width_norm / 2.0) * input_length
        right = (center + width_norm / 2.0) * input_length
        width = right - left
        gts.append(
            GroundTruth(
                cid=cid,
                left=float(left),
                right=float(right),
                class_name=CLASS_NAMES[cid],
                duration_label=duration_label(width, duration_edges),
                width=float(width),
                sample_index=sample_index,
                sample_id=sample_id,
                split=split,
                snr=snr,
            )
        )
    return gts


def _best_candidate(gt: GroundTruth, candidates: list[Candidate], same_class: bool) -> dict[str, Any] | None:
    best: dict[str, Any] | None = None
    for cand in candidates:
        if same_class and cand.cid != gt.cid:
            continue
        iou = iou_1d(gt.left, gt.right, cand.left, cand.right)
        if best is None or iou > best["iou"] or (iou == best["iou"] and cand.aux_score > best["candidate"].aux_score):
            best = {"candidate": cand, "iou": float(iou)}
    return best


def _row(
    gt: GroundTruth,
    reason: str,
    threshold: float,
    best: dict[str, Any] | None,
) -> dict[str, Any]:
    cand = best["candidate"] if best else None
    iou = float(best["iou"]) if best else 0.0
    return {
        **asdict(gt),
        "reason": reason,
        "threshold": float(threshold),
        "best_iou": iou,
        "best_cid": cand.cid if cand else None,
        "best_class_name": CLASS_NAMES[cand.cid] if cand and 0 <= cand.cid < len(CLASS_NAMES) else None,
        "best_raw_score": cand.raw_score if cand else None,
        "best_aux_score": cand.aux_score if cand else None,
        "best_event_prob": cand.event_prob if cand else None,
        "best_left": cand.left if cand else None,
        "best_right": cand.right if cand else None,
        "best_width": (cand.right - cand.left) if cand else None,
        "best_level": cand.level if cand else None,
        "best_point_index": cand.point_index if cand else None,
        "best_stage": cand.stage if cand else None,
        "best_removal_stage": cand.removal_stage if cand else None,
    }


def _group_counts(rows: list[dict[str, Any]], key: str) -> dict[str, dict[str, int]]:
    grouped: dict[str, Counter] = defaultdict(Counter)
    for row in rows:
        grouped[str(row.get(key))][str(row["reason"])] += 1
    return {
        group: {reason: int(counts.get(reason, 0)) for reason in REASONS}
        for group, counts in sorted(grouped.items())
    }


def _snr_counts(rows: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    if not any(row.get("snr") is not None for row in rows):
        return {}
    grouped: dict[str, Counter] = defaultdict(Counter)
    for row in rows:
        snr = row.get("snr")
        if snr is None:
            label = "unknown"
        elif float(snr) < 5:
            label = "snr_lt_5"
        elif float(snr) < 10:
            label = "snr_5_10"
        else:
            label = "snr_ge_10"
        grouped[label][str(row["reason"])] += 1
    return {
        group: {reason: int(counts.get(reason, 0)) for reason in REASONS}
        for group, counts in sorted(grouped.items())
    }


def _extract_snr(row_meta: dict) -> float | None:
    for key in ("snr", "SNR", "snr_db", "snr_label"):
        value = row_meta.get(key)
        if value is None:
            continue
        try:
            return float(value)
        except (TypeError, ValueError):
            continue
    return None


def _write_cases_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = [
        "sample_index",
        "sample_id",
        "split",
        "class_name",
        "duration_label",
        "width",
        "snr",
        "reason",
        "threshold",
        "best_iou",
        "best_class_name",
        "best_raw_score",
        "best_aux_score",
        "best_event_prob",
        "best_width",
        "best_level",
        "best_stage",
        "best_removal_stage",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})


def _write_markdown(path: Path, report: dict[str, Any]) -> None:
    lines = [
        "# P2 Post-Decode Failure Audit",
        "",
        f"- run_tag: `{report['run_tag']}`",
        f"- split: `{report['split']}`",
        f"- threshold: {report['threshold']:.3f}",
        f"- low_score: {report['low_score']:.3f}",
        f"- event_aux_score_mode: `{report['event_aux_score_mode']}`",
        f"- nms_iou: {report['nms_iou']:.3f}",
        f"- topk_per_level: {report['topk_per_level']}",
        f"- n_gt: {report['n_gt']}",
        f"- recall_at_operating_threshold: {_fmt(report['recall_at_operating_threshold'])}",
        "",
        "## Reason Counts",
        "",
        "| Reason | Count |",
        "|---|---:|",
    ]
    for reason, count in report["reason_counts"].items():
        lines.append(f"| {reason} | {count} |")
    lines.extend(["", "## By Duration", ""])
    lines.extend(_table_group(report.get("by_duration") or {}))
    lines.extend(["", "## By Class", ""])
    lines.extend(_table_group(report.get("by_class") or {}))
    if report.get("by_snr"):
        lines.extend(["", "## By SNR", ""])
        lines.extend(_table_group(report["by_snr"]))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _table_group(grouped: dict[str, dict[str, int]]) -> list[str]:
    lines = ["| Group | " + " | ".join(REASONS) + " |"]
    lines.append("|---|" + "|".join(["---:"] * len(REASONS)) + "|")
    for group, counts in grouped.items():
        values = [str(counts.get(reason, 0)) for reason in REASONS]
        lines.append(f"| {group} | " + " | ".join(values) + " |")
    return lines


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, tuple):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return value


def _fmt(value: Any) -> str:
    if value is None:
        return "NA"
    try:
        return f"{float(value):.3f}"
    except (TypeError, ValueError):
        return str(value)
