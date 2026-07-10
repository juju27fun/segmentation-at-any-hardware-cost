#!/usr/bin/env python3
"""Summarize the P2 hard-C1 ablation matrix."""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any


ABLATIONS = (
    "raw",
    "raw_hilbert",
    "raw_hilbert_stft",
    "full_current",
    "full_plain",
    "full_event_aux",
    "full_scale_ord",
    "full_class_balanced",
)


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _run_id_parts(run_tag: str) -> tuple[str | None, int | None]:
    match = re.search(r"abl_c1_(?P<name>.+)_s(?P<seed>\d+)$", run_tag)
    if not match:
        return None, None
    return match.group("name"), int(match.group("seed"))


def _diagnostic_path(output_dir: Path, run_tag: str) -> Path:
    return output_dir / "diagnostics" / f"diagnostics_{run_tag}_test.json"


def _metric(row: dict | None, key: str) -> float | None:
    if row is None:
        return None
    value = row.get(key)
    return None if value is None else float(value)


def _class_ap(diagnostic: dict | None, class_id: int) -> float | None:
    if diagnostic is None:
        return None
    row = (diagnostic.get("pr_curves") or {}).get(str(class_id))
    return _metric(row, "ap")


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


def load_rows(output_dir: Path, suffix: str) -> list[dict]:
    calibrated_path = output_dir / f"calibrated_thresholds{suffix}.json"
    reports = _load_json(calibrated_path) if calibrated_path.is_file() else []
    rows: list[dict] = []
    for report in reports:
        run_tag = str(report["run_tag"])
        ablation, seed = _run_id_parts(run_tag)
        if ablation is None or seed is None:
            continue
        diagnostic = _load_json(_diagnostic_path(output_dir, run_tag)) if _diagnostic_path(output_dir, run_tag).is_file() else None
        test = report.get("test_at_threshold") or {}
        row = {
            "run_tag": run_tag,
            "ablation": ablation,
            "seed": seed,
            "target_fpr": report.get("max_background_fpr"),
            "threshold": report.get("chosen_threshold"),
            "selection_status": report.get("selection_status"),
            "known_mAP@0.5": _metric(test, "known_mAP@0.5"),
            "event_AP@0.5": _metric(test, "event_AP@0.5"),
            "event_recall@0.5": _metric(test, "event_recall@0.5"),
            "background_fpr": _metric(test, "background_fpr"),
            "ap_2um": _class_ap(diagnostic, 0),
            "ap_4um": _class_ap(diagnostic, 1),
            "ap_10um": _class_ap(diagnostic, 2),
            "event_tp": _tide_count(diagnostic, "TP", event=True),
            "event_missed": _tide_count(diagnostic, "missed", event=True),
            "known_cls_errors": _tide_count(diagnostic, "cls"),
            "known_loc_errors": _tide_count(diagnostic, "loc"),
            "very_long_mAP@0.5": _duration_map(diagnostic, "very_long"),
            "dominant_failure": (diagnostic or {}).get("dominant_failure", {}).get("label"),
        }
        rows.append(row)
    rows.sort(key=lambda row: (float(row.get("target_fpr") or 0.0), str(row["ablation"]), int(row["seed"])))
    return rows


def summarize(rows: list[dict]) -> dict:
    target_fprs = sorted({float(row.get("target_fpr") or 0.0) for row in rows})
    primary_target = 0.05 if 0.05 in target_fprs else (target_fprs[0] if target_fprs else None)
    primary_rows = [row for row in rows if primary_target is not None and float(row.get("target_fpr") or 0.0) == primary_target]

    by_ablation: dict[str, list[dict]] = defaultdict(list)
    for row in primary_rows:
        by_ablation[str(row["ablation"])].append(row)

    by_ablation_target = []
    for target_fpr in target_fprs:
        target_rows = [row for row in rows if float(row.get("target_fpr") or 0.0) == target_fpr]
        grouped: dict[str, list[dict]] = defaultdict(list)
        for row in target_rows:
            grouped[str(row["ablation"])].append(row)
        for ablation in ABLATIONS:
            by_ablation_target.append(_aggregate_ablation(ablation, grouped.get(ablation, []), target_fpr=target_fpr))

    aggregate = []
    for ablation in ABLATIONS:
        group = by_ablation.get(ablation, [])
        aggregate.append(_aggregate_ablation(ablation, group, target_fpr=primary_target))

    raw = next((row for row in aggregate if row["ablation"] == "raw"), None)
    full_plain = next((row for row in aggregate if row["ablation"] == "full_plain"), None)
    event_aux = next((row for row in aggregate if row["ablation"] == "full_event_aux"), None)
    scale_ord = next((row for row in aggregate if row["ablation"] == "full_scale_ord"), None)
    class_balanced = next((row for row in aggregate if row["ablation"] == "full_class_balanced"), None)
    diagnosis = infer_component_diagnosis(
        raw=raw,
        full_plain=full_plain,
        event_aux=event_aux,
        scale_ord=scale_ord,
        class_balanced=class_balanced,
    )
    run_keys = {
        str(row.get("run_tag") or f"{row.get('ablation')}:seed{row.get('seed')}")
        for row in rows
    }
    return {
        "status": "ok" if rows else "missing",
        "rows": len(rows),
        "runs": len(run_keys),
        "target_fprs": target_fprs,
        "primary_target_fpr": primary_target,
        "per_run": rows,
        "by_ablation": aggregate,
        "by_ablation_target": by_ablation_target,
        "component_diagnosis": diagnosis,
    }


def infer_component_diagnosis(**groups: dict | None) -> dict:
    raw = groups.get("raw") or {}
    full_plain = groups.get("full_plain") or {}
    event_aux = groups.get("event_aux") or {}
    scale_ord = groups.get("scale_ord") or {}
    class_balanced = groups.get("class_balanced") or {}
    raw_map = raw.get("known_mAP@0.5_mean")
    full_map = full_plain.get("known_mAP@0.5_mean")
    event_map = event_aux.get("known_mAP@0.5_mean")
    scale_map = scale_ord.get("known_mAP@0.5_mean")
    balanced_map = class_balanced.get("known_mAP@0.5_mean")
    raw_recall = raw.get("event_recall@0.5_mean")
    event_recall = event_aux.get("event_recall@0.5_mean")
    scale_gap = scale_ord.get("seed_gap_known_mAP@0.5")
    full_gap = full_plain.get("seed_gap_known_mAP@0.5")

    labels: list[str] = []
    evidence: dict[str, Any] = {
        "raw_mAP": raw_map,
        "full_plain_mAP": full_map,
        "event_aux_mAP": event_map,
        "scale_ord_mAP": scale_map,
        "class_balanced_mAP": balanced_map,
        "raw_event_recall": raw_recall,
        "event_aux_event_recall": event_recall,
        "full_plain_seed_gap": full_gap,
        "scale_ord_seed_gap": scale_gap,
    }

    if raw_map is not None and full_map is not None and full_map < raw_map - 0.05:
        labels.append("multimodal_feature_stack_underperforms_raw")
    if full_map is not None and event_map is not None and event_map < full_map - 0.05:
        labels.append("event_aux_hurts_calibrated_mAP")
    if raw_recall is not None and event_recall is not None and event_recall < raw_recall - 0.10:
        labels.append("event_aux_collapses_recall")
    if full_map is not None and scale_map is not None and scale_map < full_map - 0.05:
        labels.append("scale_ordinal_hurts_calibrated_mAP")
    if scale_gap is not None and scale_gap > 0.10:
        labels.append("scale_ordinal_seed_instability")
    if full_gap is not None and full_gap > 0.10:
        labels.append("plain_multimodal_seed_instability")
    if raw_map is not None and balanced_map is not None and balanced_map > raw_map + 0.05:
        labels.append("class_balancing_promising")
    if not labels:
        labels.append("no_single_component_identified")

    return {
        "labels": labels,
        "primary": labels[0],
        "evidence": evidence,
        "recommended_next_step": _recommend(labels),
    }


def _aggregate_ablation(ablation: str, rows: list[dict], target_fpr: float | None = None) -> dict:
    run_keys = {
        str(row.get("run_tag") or f"{row.get('ablation', ablation)}:seed{row.get('seed')}")
        for row in rows
    }
    out: dict[str, Any] = {
        "ablation": ablation,
        "target_fpr": target_fpr,
        "runs": len(run_keys),
        "rows": len(rows),
    }
    numeric_keys = [
        "known_mAP@0.5",
        "event_AP@0.5",
        "event_recall@0.5",
        "background_fpr",
        "ap_2um",
        "ap_4um",
        "ap_10um",
        "event_missed",
        "very_long_mAP@0.5",
    ]
    for key in numeric_keys:
        values = [float(row[key]) for row in rows if row.get(key) is not None]
        out[f"{key}_mean"] = sum(values) / len(values) if values else None
        if len(values) > 1:
            out[f"{key}_min"] = min(values)
            out[f"{key}_max"] = max(values)
    maps_by_seed = [float(row["known_mAP@0.5"]) for row in rows if row.get("known_mAP@0.5") is not None]
    out["seed_gap_known_mAP@0.5"] = max(maps_by_seed) - min(maps_by_seed) if len(maps_by_seed) > 1 else None
    failures = sorted({str(row.get("dominant_failure")) for row in rows if row.get("dominant_failure")})
    out["dominant_failures"] = failures
    return out


def _recommend(labels: list[str]) -> str:
    if "multimodal_feature_stack_underperforms_raw" in labels:
        return "Audit channel normalization/features and compare full_plain against raw before adding objectives."
    if "event_aux_collapses_recall" in labels or "event_aux_hurts_calibrated_mAP" in labels:
        return "Disable event-aux score multiplication or calibrate it separately from FCOS detection scores."
    if "scale_ordinal_seed_instability" in labels or "scale_ordinal_hurts_calibrated_mAP" in labels:
        return "Remove or redesign the scale-ordinal regularizer before longer runs."
    if "class_balancing_promising" in labels:
        return "Promote class-balanced objective to the next hard-C1 candidate."
    return "Inspect per-run diagnostics; no single ablation explains the collapse yet."


def write_outputs(output_dir: Path, report: dict) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "hard_c1_ablation_summary.json"
    md_path = output_dir / "hard_c1_ablation_summary.md"
    csv_path = output_dir / "hard_c1_ablation_summary.csv"
    json_path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    _write_csv(csv_path, report["per_run"])
    _write_markdown(md_path, report)


def _write_csv(path: Path, rows: list[dict]) -> None:
    fields = [
        "ablation",
        "seed",
        "target_fpr",
        "threshold",
        "known_mAP@0.5",
        "event_recall@0.5",
        "background_fpr",
        "ap_2um",
        "ap_4um",
        "ap_10um",
        "event_missed",
        "very_long_mAP@0.5",
        "dominant_failure",
        "run_tag",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fields})


def _write_markdown(path: Path, report: dict) -> None:
    lines = [
        "# P2 Hard-C1 Ablation Summary",
        "",
        f"- status: {report['status']}",
        f"- runs: {report['runs']}",
        f"- rows: {report.get('rows', report['runs'])}",
        f"- primary_target_fpr: {report.get('primary_target_fpr')}",
        f"- primary_diagnosis: {report['component_diagnosis']['primary']}",
        f"- recommended_next_step: {report['component_diagnosis']['recommended_next_step']}",
        "",
        "## Primary Target Ablations",
        "",
        "| Ablation | Target FPR | Runs | mAP@0.5 mean | Recall mean | FPR mean | Seed gap | Very-long mAP mean | Dominant failures |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in report["by_ablation"]:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["ablation"]),
                    _fmt(row.get("target_fpr")),
                    str(row["runs"]),
                    _fmt(row.get("known_mAP@0.5_mean")),
                    _fmt(row.get("event_recall@0.5_mean")),
                    _fmt(row.get("background_fpr_mean")),
                    _fmt(row.get("seed_gap_known_mAP@0.5")),
                    _fmt(row.get("very_long_mAP@0.5_mean")),
                    ", ".join(row.get("dominant_failures") or []),
                ]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "## Ablations By Target FPR",
            "",
            "| Ablation | Target FPR | Runs | mAP@0.5 mean | Event AP mean | Recall mean | FPR mean |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in report.get("by_ablation_target", []):
        if row.get("runs", 0) == 0:
            continue
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["ablation"]),
                    _fmt(row.get("target_fpr")),
                    str(row["runs"]),
                    _fmt(row.get("known_mAP@0.5_mean")),
                    _fmt(row.get("event_AP@0.5_mean")),
                    _fmt(row.get("event_recall@0.5_mean")),
                    _fmt(row.get("background_fpr_mean")),
                ]
            )
            + " |"
        )
    lines.extend(["", "## Per-Run Details", "", "| Ablation | Seed | Target FPR | Threshold | mAP@0.5 | Recall | FPR | 2um AP | 4um AP | 10um AP | Missed | Very-long mAP | Failure |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"])
    for row in report["per_run"]:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row.get("ablation")),
                    str(row.get("seed")),
                    _fmt(row.get("target_fpr")),
                    _fmt(row.get("threshold")),
                    _fmt(row.get("known_mAP@0.5")),
                    _fmt(row.get("event_recall@0.5")),
                    _fmt(row.get("background_fpr")),
                    _fmt(row.get("ap_2um")),
                    _fmt(row.get("ap_4um")),
                    _fmt(row.get("ap_10um")),
                    str(row.get("event_missed")),
                    _fmt(row.get("very_long_mAP@0.5")),
                    str(row.get("dominant_failure")),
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
    parser.add_argument("--output-dir", default="artifacts/segmentation-at-any-hardware-cost/p2_hard_c1_ablation")
    parser.add_argument("--calibration-suffix", default="_fpr005")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    rows = load_rows(output_dir, args.calibration_suffix)
    report = summarize(rows)
    write_outputs(output_dir, report)
    print(json.dumps({"status": report["status"], "primary": report["component_diagnosis"]["primary"]}, indent=2))


if __name__ == "__main__":
    main()
