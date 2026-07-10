#!/usr/bin/env python3
"""Summarize P2 event-gate post-hoc and retraining sweeps."""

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


def _stage_b_candidate(run_tag: str) -> str:
    match = re.search(r"event_gate_(?P<label>.+)_s\d+$", run_tag)
    return match.group("label") if match else run_tag


def _stage_a_label(path: Path, suffix: str) -> str | None:
    stem = path.stem
    prefix = "calibrated_thresholds_stageA_"
    if not stem.startswith(prefix) or not stem.endswith(suffix):
        return None
    return stem[len(prefix) : -len(suffix)]


def _diagnostic(output_dir: Path, run_tag: str, stage: str, candidate: str) -> dict | None:
    suffix = f"_stageA_{candidate}" if stage == "stageA" else ""
    path = output_dir / "diagnostics" / f"diagnostics_{run_tag}{suffix}_test.json"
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


def _baseline(source_summary: Path) -> dict:
    if not source_summary.is_file():
        return {}
    report = _load_json(source_summary)
    rows = [row for row in report.get("per_run", []) if row.get("ablation") == "full_plain"]
    agg = next(
        (row for row in report.get("by_ablation", []) if row.get("ablation") == "full_plain"),
        {},
    )
    return {
        "known_mAP@0.5_mean": agg.get("known_mAP@0.5_mean"),
        "event_recall@0.5_mean": agg.get("event_recall@0.5_mean"),
        "background_fpr_mean": agg.get("background_fpr_mean"),
        "very_long_mAP@0.5_mean": agg.get("very_long_mAP@0.5_mean"),
        "known_cls_errors_mean": _mean([float(row["known_cls_errors"]) for row in rows if row.get("known_cls_errors") is not None]),
    }


def load_rows(output_dir: Path, calibration_suffix: str) -> list[dict]:
    rows: list[dict] = []
    for path in sorted(output_dir.glob(f"calibrated_thresholds_stageA_*{calibration_suffix}.json")):
        candidate = _stage_a_label(path, calibration_suffix)
        if candidate is None:
            continue
        for report in _load_json(path):
            run_tag = str(report["run_tag"])
            diag = _diagnostic(output_dir, run_tag, "stageA", candidate)
            test = report.get("test_at_threshold") or {}
            rows.append(
                _row_from_report(
                    stage="stageA",
                    candidate=candidate,
                    run_tag=run_tag,
                    report=report,
                    test=test,
                    diagnostic=diag,
                )
            )
    stage_b_path = output_dir / f"calibrated_thresholds_stageB{calibration_suffix}.json"
    if stage_b_path.is_file():
        for report in _load_json(stage_b_path):
            run_tag = str(report["run_tag"])
            candidate = _stage_b_candidate(run_tag)
            diag = _diagnostic(output_dir, run_tag, "stageB", candidate)
            test = report.get("test_at_threshold") or {}
            rows.append(
                _row_from_report(
                    stage="stageB",
                    candidate=candidate,
                    run_tag=run_tag,
                    report=report,
                    test=test,
                    diagnostic=diag,
                )
            )
    rows.sort(key=lambda row: (row["stage"], row["candidate"], row["seed"] or -1, row["run_tag"]))
    return rows


def _row_from_report(
    *,
    stage: str,
    candidate: str,
    run_tag: str,
    report: dict,
    test: dict,
    diagnostic: dict | None,
) -> dict:
    run_weight = _parse_weight(candidate)
    return {
        "stage": stage,
        "candidate": candidate,
        "run_tag": run_tag,
        "seed": _seed(run_tag),
        "event_aux_score_mode": report.get("event_aux_score_mode"),
        "event_aux_gate_threshold": report.get("event_aux_gate_threshold"),
        "event_aux_weight": run_weight,
        "threshold": report.get("chosen_threshold"),
        "known_mAP@0.5": _metric(test, "known_mAP@0.5"),
        "event_AP@0.5": _metric(test, "event_AP@0.5"),
        "event_recall@0.5": _metric(test, "event_recall@0.5"),
        "background_fpr": _metric(test, "background_fpr"),
        "known_cls_errors": _tide_count(diagnostic, "cls"),
        "known_loc_errors": _tide_count(diagnostic, "loc"),
        "known_dup_errors": _tide_count(diagnostic, "dup"),
        "event_missed": _tide_count(diagnostic, "missed", event=True),
        "event_dup": _tide_count(diagnostic, "dup", event=True),
        "very_long_mAP@0.5": _duration_map(diagnostic, "very_long"),
        "diagnostic_available": diagnostic is not None,
    }


def _parse_weight(candidate: str) -> float | None:
    match = re.search(r"w(?P<value>\d{3})", candidate)
    if not match:
        return None
    return int(match.group("value")) / 100.0


def summarize(rows: list[dict], baseline: dict) -> dict:
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        groups[(str(row["stage"]), str(row["candidate"]))].append(row)
    aggregate = []
    for (stage, candidate), group in sorted(groups.items()):
        aggregate.append(_aggregate(stage, candidate, group, baseline))
    selected = select_stage_a_modes(aggregate, baseline)
    return {
        "status": "ok" if rows else "missing",
        "runs": len(rows),
        "baseline": baseline,
        "per_run": rows,
        "by_candidate": aggregate,
        "selected_stage_a_modes": selected,
    }


def _aggregate(stage: str, candidate: str, rows: list[dict], baseline: dict) -> dict:
    out: dict[str, Any] = {"stage": stage, "candidate": candidate, "runs": len(rows)}
    for key in (
        "known_mAP@0.5",
        "event_AP@0.5",
        "event_recall@0.5",
        "background_fpr",
        "known_cls_errors",
        "known_loc_errors",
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
    out["event_aux_score_mode"] = rows[0].get("event_aux_score_mode") if rows else None
    out["event_aux_gate_threshold"] = rows[0].get("event_aux_gate_threshold") if rows else None
    out["accepted"] = _accepted(out, baseline)
    out["rejection_reasons"] = _rejection_reasons(out, baseline)
    return out


def _accepted(row: dict, baseline: dict) -> bool:
    return not _rejection_reasons(row, baseline)


def _rejection_reasons(row: dict, baseline: dict) -> list[str]:
    reasons = []
    full_map = baseline.get("known_mAP@0.5_mean")
    full_recall = baseline.get("event_recall@0.5_mean")
    full_cls = baseline.get("known_cls_errors_mean")
    full_very_long = baseline.get("very_long_mAP@0.5_mean")
    map_mean = row.get("known_mAP@0.5_mean")
    recall_mean = row.get("event_recall@0.5_mean")
    fpr_mean = row.get("background_fpr_mean")
    gap = row.get("seed_gap_known_mAP@0.5")
    cls_mean = row.get("known_cls_errors_mean")
    very_long = row.get("very_long_mAP@0.5_mean")
    if fpr_mean is not None and fpr_mean > 0.05:
        reasons.append("fpr_above_005")
    if gap is not None and gap > 0.10:
        reasons.append("seed_gap_above_010")
    if full_cls is not None and cls_mean is not None and cls_mean > 1.5 * float(full_cls):
        reasons.append("class_errors_above_1p5x_full_plain")
    if full_very_long is not None and very_long is not None and very_long < float(full_very_long) - 0.005:
        reasons.append("very_long_regression")
    if full_map is not None and full_recall is not None and map_mean is not None and recall_mean is not None:
        map_win = map_mean >= float(full_map) + 0.02
        recall_win = recall_mean >= float(full_recall) + 0.08 and map_mean >= float(full_map) - 0.01
        if not (map_win or recall_win):
            reasons.append("insufficient_map_recall_gain")
    return reasons


def select_stage_a_modes(aggregate: list[dict], baseline: dict) -> list[dict]:
    stage_a = [row for row in aggregate if row.get("stage") == "stageA"]
    if not stage_a:
        return []
    accepted = [row for row in stage_a if row.get("accepted")]
    pool = accepted or stage_a
    pool.sort(
        key=lambda row: (
            float(row.get("known_mAP@0.5_mean") or -1.0),
            float(row.get("event_recall@0.5_mean") or -1.0),
            -float(row.get("known_cls_errors_mean") or 1e9),
        ),
        reverse=True,
    )
    best_map = float(pool[0].get("known_mAP@0.5_mean") or -1.0)
    selected = [
        row for row in pool
        if float(row.get("known_mAP@0.5_mean") or -1.0) >= best_map - 0.02
    ][:2]
    return [
        {
            "candidate": row["candidate"],
            "event_aux_score_mode": row.get("event_aux_score_mode"),
            "event_aux_gate_threshold": row.get("event_aux_gate_threshold"),
            "accepted": bool(row.get("accepted")),
            "rejection_reasons": row.get("rejection_reasons") or [],
            "known_mAP@0.5_mean": row.get("known_mAP@0.5_mean"),
            "event_recall@0.5_mean": row.get("event_recall@0.5_mean"),
        }
        for row in selected
    ]


def write_outputs(output_dir: Path, report: dict) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "event_gate_tuning_summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    (output_dir / "selected_stage_a_modes.json").write_text(
        json.dumps(report["selected_stage_a_modes"], indent=2, allow_nan=False),
        encoding="utf-8",
    )
    _write_csv(output_dir / "event_gate_tuning_summary.csv", report["per_run"])
    _write_markdown(output_dir / "event_gate_tuning_summary.md", report)


def _write_csv(path: Path, rows: list[dict]) -> None:
    fields = [
        "stage",
        "candidate",
        "seed",
        "event_aux_score_mode",
        "event_aux_gate_threshold",
        "event_aux_weight",
        "threshold",
        "known_mAP@0.5",
        "event_recall@0.5",
        "background_fpr",
        "known_cls_errors",
        "known_dup_errors",
        "event_missed",
        "event_dup",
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
        "# P2 Event-Gate Tuning Summary",
        "",
        f"- status: {report['status']}",
        f"- runs: {report['runs']}",
        f"- selected_stage_a_modes: {', '.join(row['candidate'] for row in report['selected_stage_a_modes']) or '-'}",
        "",
        "## Candidates",
        "",
        "| Stage | Candidate | Runs | Accepted | mAP@0.5 | Recall | FPR | Seed gap | Class err | Dup | Missed | Very-long mAP | Reasons |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in report["by_candidate"]:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["stage"]),
                    str(row["candidate"]),
                    str(row["runs"]),
                    "yes" if row.get("accepted") else "no",
                    _fmt(row.get("known_mAP@0.5_mean")),
                    _fmt(row.get("event_recall@0.5_mean")),
                    _fmt(row.get("background_fpr_mean")),
                    _fmt(row.get("seed_gap_known_mAP@0.5")),
                    _fmt(row.get("known_cls_errors_mean")),
                    _fmt(row.get("known_dup_errors_mean")),
                    _fmt(row.get("event_missed_mean")),
                    _fmt(row.get("very_long_mAP@0.5_mean")),
                    ", ".join(row.get("rejection_reasons") or []),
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
    parser.add_argument("--output-dir", default="artifacts/segmentation-at-any-hardware-cost/p2_event_gate_tuning")
    parser.add_argument(
        "--source-summary",
        default="artifacts/segmentation-at-any-hardware-cost/p2_hard_c1_ablation/hard_c1_ablation_summary.json",
    )
    parser.add_argument("--calibration-suffix", default="_fpr005")
    parser.add_argument(
        "--select-shell",
        action="store_true",
        help="Print selected modes as candidate|mode|gate_threshold lines for shell runners.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    report = summarize(load_rows(output_dir, args.calibration_suffix), _baseline(Path(args.source_summary)))
    write_outputs(output_dir, report)
    if args.select_shell:
        for row in report["selected_stage_a_modes"]:
            print(
                "|".join(
                    [
                        str(row["candidate"]),
                        str(row.get("event_aux_score_mode") or "none"),
                        str(row.get("event_aux_gate_threshold") or 0.5),
                    ]
                )
            )
    else:
        print(json.dumps({"status": report["status"], "runs": report["runs"]}, indent=2))


if __name__ == "__main__":
    main()
