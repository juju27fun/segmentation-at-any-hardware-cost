#!/usr/bin/env python3
"""Summarize P2 class-disambiguation tuning runs."""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _metric(row: dict | None, key: str) -> float | None:
    if row is None:
        return None
    value = row.get(key)
    return None if value is None else float(value)


def _seed(run_tag: str) -> int | None:
    match = re.search(r"_s(?P<seed>\d+)$", run_tag)
    return int(match.group("seed")) if match else None


def _weight_label(run_tag: str) -> str:
    match = re.search(r"classstable_(?P<label>[A-Za-z0-9]+(?:_[A-Za-z0-9]+)*)_s\d+$", run_tag)
    if match:
        return match.group("label")
    match = re.search(r"classdisambig_(?P<label>w\d+)_s\d+$", run_tag)
    return match.group("label") if match else "w010"


def _stage_label(path: Path, prefix: str, suffix: str) -> str | None:
    stem = path.stem
    if not stem.startswith(prefix) or not stem.endswith(suffix):
        return None
    return stem[len(prefix) : -len(suffix)]


def _diagnostic(output_dir: Path, run_tag: str, stage: str, label: str) -> dict | None:
    path = output_dir / "diagnostics" / f"diagnostics_{run_tag}_{stage}_{label}_test.json"
    return _load_json(path) if path.is_file() else None


def _tide_count(diagnostic: dict | None, key: str, event: bool = False) -> int | None:
    if diagnostic is None:
        return None
    name = "event_tide" if event else "tide"
    value = ((diagnostic.get(name) or {}).get("counts") or {}).get(key)
    return None if value is None else int(value)


def _duration_map(diagnostic: dict | None, label: str) -> float | None:
    if diagnostic is None:
        return None
    rows = ((diagnostic.get("scale_metrics") or {}).get("by_duration") or {}).get("bins") or []
    for row in rows:
        if row.get("label") == label:
            return _metric(row, "mAP@0.5")
    return None


def _baselines(event_gate_summary: Path) -> dict:
    report = _load_json(event_gate_summary) if event_gate_summary.is_file() else {}
    full_plain = report.get("baseline") or {}
    w010 = next(
        (
            row for row in report.get("by_candidate", [])
            if row.get("stage") == "stageB" and row.get("candidate") == "w010_product"
        ),
        {},
    )
    return {
        "full_plain": full_plain,
        "w010_product": {
            "known_mAP@0.5_mean": w010.get("known_mAP@0.5_mean"),
            "event_recall@0.5_mean": w010.get("event_recall@0.5_mean"),
            "background_fpr_mean": w010.get("background_fpr_mean"),
            "known_cls_errors_mean": w010.get("known_cls_errors_mean"),
            "very_long_mAP@0.5_mean": w010.get("very_long_mAP@0.5_mean"),
            "seed_gap_known_mAP@0.5": w010.get("seed_gap_known_mAP@0.5"),
        },
    }


def load_rows(output_dir: Path, suffix: str) -> list[dict]:
    rows = []
    for path in sorted(output_dir.glob(f"per_class_thresholds_stageA_*{suffix}.json")):
        label = _stage_label(path, "per_class_thresholds_stageA_", suffix)
        if label is None:
            continue
        for report in _load_json(path):
            run_tag = str(report["run_tag"])
            rows.append(_row("stageA", label, run_tag, report, _diagnostic(output_dir, run_tag, "stageA", label)))
    for path in sorted(output_dir.glob(f"per_class_thresholds_stageB_*{suffix}.json")):
        label = _stage_label(path, "per_class_thresholds_stageB_", suffix)
        if label is None:
            continue
        for report in _load_json(path):
            run_tag = str(report["run_tag"])
            candidate = f"{_weight_label(run_tag)}_{label}"
            rows.append(_row("stageB", candidate, run_tag, report, _diagnostic(output_dir, run_tag, "stageB", label)))
    rows.sort(key=lambda row: (row["stage"], row["candidate"], row["seed"] or -1))
    return rows


def _row(stage: str, candidate: str, run_tag: str, report: dict, diagnostic: dict | None) -> dict:
    test = report.get("test_at_thresholds") or {}
    return {
        "stage": stage,
        "candidate": candidate,
        "run_tag": run_tag,
        "seed": _seed(run_tag),
        "event_aux_score_mode": report.get("event_aux_score_mode"),
        "event_aux_gate_threshold": report.get("event_aux_gate_threshold"),
        "event_class_aux_score_mode": report.get("event_class_aux_score_mode"),
        "thresholds": report.get("chosen_thresholds"),
        "known_mAP@0.5": _metric(test, "known_mAP@0.5"),
        "event_AP@0.5": _metric(test, "event_AP@0.5"),
        "event_recall@0.5": _metric(test, "event_recall@0.5"),
        "background_fpr": _metric(test, "background_fpr"),
        "ap_2um": _metric((test.get("per_class_AP@0.5") or {}), "2um"),
        "ap_4um": _metric((test.get("per_class_AP@0.5") or {}), "4um"),
        "ap_10um": _metric((test.get("per_class_AP@0.5") or {}), "10um"),
        "known_cls_errors": _tide_count(diagnostic, "cls"),
        "known_dup_errors": _tide_count(diagnostic, "dup"),
        "event_missed": _tide_count(diagnostic, "missed", event=True),
        "event_dup": _tide_count(diagnostic, "dup", event=True),
        "very_long_mAP@0.5": _duration_map(diagnostic, "very_long"),
        "diagnostic_available": diagnostic is not None,
    }


def summarize(
    rows: list[dict],
    baselines: dict,
    *,
    class_error_policy: str = "required",
    max_seed_fpr: float = 0.05,
) -> dict:
    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["stage"]), str(row["candidate"]))].append(row)
    by_candidate = [
        _aggregate(
            stage,
            candidate,
            group,
            baselines,
            class_error_policy=class_error_policy,
            max_seed_fpr=max_seed_fpr,
        )
        for (stage, candidate), group in sorted(grouped.items())
    ]
    return {
        "status": "ok" if rows else "missing",
        "runs": len(rows),
        "class_error_policy": class_error_policy,
        "max_seed_fpr": float(max_seed_fpr),
        "baselines": baselines,
        "per_run": rows,
        "by_candidate": by_candidate,
        "selected_candidates": _select(by_candidate),
    }


def _aggregate(
    stage: str,
    candidate: str,
    rows: list[dict],
    baselines: dict,
    *,
    class_error_policy: str,
    max_seed_fpr: float,
) -> dict:
    out: dict[str, Any] = {"stage": stage, "candidate": candidate, "runs": len(rows)}
    for key in (
        "known_mAP@0.5",
        "event_AP@0.5",
        "event_recall@0.5",
        "background_fpr",
        "ap_2um",
        "ap_4um",
        "ap_10um",
        "known_cls_errors",
        "known_dup_errors",
        "event_missed",
        "event_dup",
        "very_long_mAP@0.5",
    ):
        values = [float(row[key]) for row in rows if row.get(key) is not None]
        out[f"{key}_mean"] = _mean(values)
        if len(values) > 1:
            out[f"{key}_min"] = min(values)
            out[f"{key}_max"] = max(values)
    maps = [float(row["known_mAP@0.5"]) for row in rows if row.get("known_mAP@0.5") is not None]
    out["seed_gap_known_mAP@0.5"] = max(maps) - min(maps) if len(maps) > 1 else None
    out["diagnostics_complete"] = bool(rows) and all(
        bool(row.get("diagnostic_available", True)) for row in rows
    )
    out["rejection_reasons"] = _rejection_reasons(
        out,
        baselines,
        class_error_policy=class_error_policy,
        max_seed_fpr=max_seed_fpr,
    )
    out["warnings"] = _warnings(out, baselines, class_error_policy=class_error_policy)
    out["promoted"] = not out["rejection_reasons"]
    out["full_acceptance"] = _full_acceptance(out, baselines)
    return out


def _rejection_reasons(
    row: dict,
    baselines: dict,
    *,
    class_error_policy: str,
    max_seed_fpr: float,
) -> list[str]:
    reasons = []
    w010 = baselines.get("w010_product") or {}
    cls_target = 0.75 * float(w010.get("known_cls_errors_mean") or 274.0)
    if not row.get("diagnostics_complete"):
        reasons.append("missing_diagnostics")
    if (row.get("known_mAP@0.5_mean") or 0.0) < 0.400:
        reasons.append("map_below_0400")
    if (row.get("event_recall@0.5_mean") or 0.0) < 0.620:
        reasons.append("recall_below_0620")
    if row.get("background_fpr_mean") is not None and row["background_fpr_mean"] > 0.050:
        reasons.append("fpr_above_005")
    if row.get("background_fpr_max") is not None and row["background_fpr_max"] > float(max_seed_fpr):
        reasons.append("any_seed_fpr_above_005")
    if (
        class_error_policy == "required"
        and (row.get("known_cls_errors_mean") is None or row["known_cls_errors_mean"] > cls_target)
    ):
        reasons.append("class_errors_not_reduced_25pct_vs_w010")
    if row.get("very_long_mAP@0.5_mean") is not None and row["very_long_mAP@0.5_mean"] < 0.040:
        reasons.append("very_long_below_0040")
    return reasons


def _warnings(row: dict, baselines: dict, *, class_error_policy: str) -> list[str]:
    warnings = []
    w010 = baselines.get("w010_product") or {}
    cls_target = 0.75 * float(w010.get("known_cls_errors_mean") or 274.0)
    if (
        class_error_policy == "preferred"
        and (row.get("known_cls_errors_mean") is None or row["known_cls_errors_mean"] > cls_target)
    ):
        warnings.append("class_errors_not_reduced_25pct_vs_w010")
    return warnings


def _full_acceptance(row: dict, baselines: dict) -> bool:
    full = baselines.get("full_plain") or {}
    full_cls = float(full.get("known_cls_errors_mean") or 102.0)
    cls_ok = row.get("known_cls_errors_mean") is not None and row["known_cls_errors_mean"] <= 1.5 * full_cls
    gap_ok = row.get("seed_gap_known_mAP@0.5") is not None and row["seed_gap_known_mAP@0.5"] <= 0.10
    return bool(row.get("promoted") and cls_ok and gap_ok)


def _select(rows: list[dict]) -> list[dict]:
    pool = [row for row in rows if row.get("promoted")] or rows
    pool.sort(
        key=lambda row: (
            bool(row.get("full_acceptance")),
            float(row.get("known_mAP@0.5_mean") or -1.0),
            float(row.get("event_recall@0.5_mean") or -1.0),
            -float(row.get("known_cls_errors_mean") or 1e9),
        ),
        reverse=True,
    )
    return [
        {
            "stage": row["stage"],
            "candidate": row["candidate"],
            "promoted": bool(row.get("promoted")),
            "full_acceptance": bool(row.get("full_acceptance")),
            "known_mAP@0.5_mean": row.get("known_mAP@0.5_mean"),
            "event_recall@0.5_mean": row.get("event_recall@0.5_mean"),
            "known_cls_errors_mean": row.get("known_cls_errors_mean"),
            "rejection_reasons": row.get("rejection_reasons") or [],
        }
        for row in pool[:3]
    ]


def write_outputs(output_dir: Path, report: dict) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "class_disambiguation_tuning_summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    _write_csv(output_dir / "class_disambiguation_tuning_summary.csv", report["per_run"])
    _write_markdown(output_dir / "class_disambiguation_tuning_summary.md", report)


def _write_csv(path: Path, rows: list[dict]) -> None:
    fields = [
        "stage",
        "candidate",
        "seed",
        "event_class_aux_score_mode",
        "known_mAP@0.5",
        "event_recall@0.5",
        "background_fpr",
        "ap_2um",
        "ap_4um",
        "ap_10um",
        "known_cls_errors",
        "known_dup_errors",
        "event_missed",
        "very_long_mAP@0.5",
        "run_tag",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fields})


def _write_markdown(path: Path, report: dict) -> None:
    lines = [
        "# P2 Class-Disambiguation Tuning Summary",
        "",
        f"- status: {report['status']}",
        f"- runs: {report['runs']}",
        f"- class_error_policy: {report.get('class_error_policy', 'required')}",
        f"- max_seed_fpr: {_fmt(report.get('max_seed_fpr', 0.05))}",
        f"- selected_candidates: {', '.join(row['candidate'] for row in report['selected_candidates']) or '-'}",
        "",
        "## Candidates",
        "",
        "| Stage | Candidate | Runs | Promoted | Full accept | mAP@0.5 | Recall | FPR mean | FPR max | Seed gap | Class err | Dup | Missed | Very-long | Reasons | Warnings |",
        "|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for row in report["by_candidate"]:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["stage"]),
                    str(row["candidate"]),
                    str(row["runs"]),
                    "yes" if row.get("promoted") else "no",
                    "yes" if row.get("full_acceptance") else "no",
                    _fmt(row.get("known_mAP@0.5_mean")),
                    _fmt(row.get("event_recall@0.5_mean")),
                    _fmt(row.get("background_fpr_mean")),
                    _fmt(row.get("background_fpr_max")),
                    _fmt(row.get("seed_gap_known_mAP@0.5")),
                    _fmt(row.get("known_cls_errors_mean")),
                    _fmt(row.get("known_dup_errors_mean")),
                    _fmt(row.get("event_missed_mean")),
                    _fmt(row.get("very_long_mAP@0.5_mean")),
                    ", ".join(row.get("rejection_reasons") or []),
                    ", ".join(row.get("warnings") or []),
                ]
            )
            + " |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _fmt(value: Any) -> str:
    if value is None:
        return "-"
    return f"{float(value):.3f}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="artifacts/segmentation-at-any-hardware-cost/p2_class_disambiguation_tuning")
    parser.add_argument(
        "--event-gate-summary",
        default="artifacts/segmentation-at-any-hardware-cost/p2_event_gate_tuning/event_gate_tuning_summary.json",
    )
    parser.add_argument("--calibration-suffix", default="_fpr005")
    parser.add_argument(
        "--class-error-policy",
        choices=["required", "preferred"],
        default="required",
        help="Whether class-error reduction is a promotion gate or a warning.",
    )
    parser.add_argument("--max-seed-fpr", type=float, default=0.05)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    report = summarize(
        load_rows(output_dir, args.calibration_suffix),
        _baselines(Path(args.event_gate_summary)),
        class_error_policy=args.class_error_policy,
        max_seed_fpr=args.max_seed_fpr,
    )
    write_outputs(output_dir, report)
    print(json.dumps({"status": report["status"], "runs": report["runs"]}, indent=2))


if __name__ == "__main__":
    main()
