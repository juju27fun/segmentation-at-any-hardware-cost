#!/usr/bin/env python3
"""Summarize a P2 augmentation screening matrix."""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any


CLASS_NAMES = ("2um", "4um", "10um")


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _metric(row: dict | None, key: str) -> float | None:
    if row is None:
        return None
    value = row.get(key)
    return None if value is None else float(value)


def _run_parts(run_tag: str) -> tuple[str, int | None]:
    seed_match = re.search(r"_s(?P<seed>\d+)(?:_e\d+)?$", run_tag)
    seed = int(seed_match.group("seed")) if seed_match else None
    candidate = run_tag
    for prefix in ("screen_", "stage3_", "jupyter_"):
        match = re.search(rf"{prefix}(?P<label>.+)_s\d+(?:_e\d+)?$", run_tag)
        if match:
            candidate = match.group("label")
            break
    return candidate, seed


def _diagnostic_path(output_dir: Path, run_tag: str) -> Path:
    return output_dir / "diagnostics" / f"diagnostics_{run_tag}_test.json"


def _class_ap(diagnostic: dict | None, class_id: int) -> float | None:
    if diagnostic is None:
        return None
    pr_row = (diagnostic.get("pr_curves") or {}).get(str(class_id))
    if pr_row is not None:
        return _metric(pr_row, "ap")
    values = ((diagnostic.get("known_map") or {}).get("per_class_AP@0.5") or [])
    if class_id < len(values) and values[class_id] is not None:
        return float(values[class_id])
    return None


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


def load_rows(output_dir: Path) -> list[dict]:
    rows = []
    for path in sorted((output_dir / "runs").glob("*.json")):
        run = _load_json(path)
        run_tag = str(run["run_tag"])
        candidate, seed = _run_parts(run_tag)
        diagnostic_path = _diagnostic_path(output_dir, run_tag)
        diagnostic = _load_json(diagnostic_path) if diagnostic_path.is_file() else None
        threshold_metrics = (diagnostic or {}).get("threshold_metrics") or {}
        rows.append(
            {
                "candidate": candidate,
                "seed": seed,
                "run_tag": run_tag,
                "diagnostic_available": diagnostic is not None,
                "known_mAP@0.5": _metric(threshold_metrics, "known_mAP@0.5")
                if diagnostic is not None
                else _metric(run, "test_mAP@0.5"),
                "event_AP@0.5": _metric(threshold_metrics, "event_AP@0.5")
                if diagnostic is not None
                else _metric(run, "test_event_AP@0.5"),
                "event_recall@0.5": _metric(threshold_metrics, "event_recall@0.5"),
                "background_fpr": _metric(threshold_metrics, "background_fpr")
                if diagnostic is not None
                else _metric(run, "test_background_fp_rate"),
                "ap_2um": _class_ap(diagnostic, 0),
                "ap_4um": _class_ap(diagnostic, 1),
                "ap_10um": _class_ap(diagnostic, 2),
                "event_missed": _tide_count(diagnostic, "missed", event=True),
                "known_cls_errors": _tide_count(diagnostic, "cls"),
                "known_loc_errors": _tide_count(diagnostic, "loc"),
                "very_long_mAP@0.5": _duration_map(diagnostic, "very_long"),
                "dominant_failure": (diagnostic or {}).get("dominant_failure", {}).get("label"),
            }
        )
    rows.sort(key=lambda row: (str(row["candidate"]), row["seed"] or -1, str(row["run_tag"])))
    return rows


def summarize(rows: list[dict], baseline_name: str = "baseline") -> dict:
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        groups[str(row["candidate"])].append(row)
    baseline = _aggregate_candidate(baseline_name, groups.get(baseline_name, []), None)
    aggregate = []
    for candidate in sorted(groups):
        row = _aggregate_candidate(candidate, groups[candidate], baseline)
        if candidate == baseline_name:
            row["promoted"] = False
            row["rejection_reasons"] = ["reference"]
        aggregate.append(row)
    return {
        "status": "ok" if rows else "missing",
        "runs": len(rows),
        "baseline_candidate": baseline_name,
        "per_run": rows,
        "by_candidate": aggregate,
        "promoted_candidates": [
            row for row in aggregate
            if row.get("candidate") != baseline_name and row.get("promoted")
        ],
    }


def _aggregate_candidate(candidate: str, rows: list[dict], baseline: dict | None) -> dict:
    out: dict[str, Any] = {"candidate": candidate, "runs": len(rows)}
    metric_keys = (
        "known_mAP@0.5",
        "event_AP@0.5",
        "event_recall@0.5",
        "background_fpr",
        "ap_2um",
        "ap_4um",
        "ap_10um",
        "event_missed",
        "known_cls_errors",
        "known_loc_errors",
        "very_long_mAP@0.5",
    )
    for key in metric_keys:
        values = [float(row[key]) for row in rows if row.get(key) is not None]
        out[f"{key}_mean"] = _mean(values)
        if len(values) > 1:
            out[f"{key}_min"] = min(values)
            out[f"{key}_max"] = max(values)
    maps = [float(row["known_mAP@0.5"]) for row in rows if row.get("known_mAP@0.5") is not None]
    recalls = [float(row["event_recall@0.5"]) for row in rows if row.get("event_recall@0.5") is not None]
    out["seed_gap_known_mAP@0.5"] = max(maps) - min(maps) if len(maps) > 1 else None
    out["seed_gap_event_recall@0.5"] = max(recalls) - min(recalls) if len(recalls) > 1 else None
    out["diagnostics_complete"] = bool(rows) and all(bool(row.get("diagnostic_available")) for row in rows)
    failures = sorted({str(row.get("dominant_failure")) for row in rows if row.get("dominant_failure")})
    out["dominant_failures"] = failures
    out["promoted"] = _promoted(out, baseline)
    out["rejection_reasons"] = _rejection_reasons(out, baseline)
    return out


def _promoted(row: dict, baseline: dict | None) -> bool:
    return not _rejection_reasons(row, baseline)


def _rejection_reasons(row: dict, baseline: dict | None) -> list[str]:
    if baseline is None or row["candidate"] == baseline.get("candidate"):
        return []
    reasons = []
    if not row.get("diagnostics_complete"):
        reasons.append("missing_diagnostics")
    map_mean = row.get("known_mAP@0.5_mean")
    recall_mean = row.get("event_recall@0.5_mean")
    fpr_mean = row.get("background_fpr_mean")
    seed_gap = row.get("seed_gap_known_mAP@0.5")
    base_map = baseline.get("known_mAP@0.5_mean")
    base_recall = baseline.get("event_recall@0.5_mean")
    base_fpr = baseline.get("background_fpr_mean")
    base_gap = baseline.get("seed_gap_known_mAP@0.5")
    if map_mean is None or base_map is None:
        reasons.append("missing_map")
    if recall_mean is None or base_recall is None:
        reasons.append("missing_recall")
    if fpr_mean is None or base_fpr is None:
        reasons.append("missing_fpr")
    if map_mean is not None and base_map is not None and recall_mean is not None and base_recall is not None:
        if map_mean < base_map + 0.005 and recall_mean < base_recall + 0.005:
            reasons.append("no_map_or_recall_gain")
    if fpr_mean is not None and base_fpr is not None and fpr_mean > base_fpr + 0.01:
        reasons.append("fpr_regression")
    if seed_gap is not None and base_gap is not None and seed_gap > base_gap + 0.05:
        reasons.append("seed_gap_regression")
    return reasons


def write_outputs(output_dir: Path, report: dict) -> None:
    (output_dir / "augmentation_stage3_summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    _write_csv(output_dir / "augmentation_stage3_summary.csv", report["per_run"])
    _write_markdown(output_dir / "augmentation_stage3_summary.md", report)


def _write_csv(path: Path, rows: list[dict]) -> None:
    fields = [
        "candidate",
        "seed",
        "known_mAP@0.5",
        "event_recall@0.5",
        "background_fpr",
        "ap_2um",
        "ap_4um",
        "ap_10um",
        "event_missed",
        "very_long_mAP@0.5",
        "dominant_failure",
        "diagnostic_available",
        "run_tag",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fields})


def _write_markdown(path: Path, report: dict) -> None:
    lines = [
        "# P2 Augmentation Stage 3 Summary",
        "",
        f"- status: {report['status']}",
        f"- runs: {report['runs']}",
        f"- baseline_candidate: {report['baseline_candidate']}",
        "",
        "## Candidates",
        "",
        "| Candidate | Runs | mAP@0.5 mean | Recall mean | FPR mean | Seed gap | Missed mean | Very-long mAP mean | Promoted | Rejection reasons |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for row in report["by_candidate"]:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["candidate"]),
                    str(row["runs"]),
                    _fmt(row.get("known_mAP@0.5_mean")),
                    _fmt(row.get("event_recall@0.5_mean")),
                    _fmt(row.get("background_fpr_mean")),
                    _fmt(row.get("seed_gap_known_mAP@0.5")),
                    _fmt(row.get("event_missed_mean")),
                    _fmt(row.get("very_long_mAP@0.5_mean")),
                    "yes" if row.get("promoted") else "no",
                    ", ".join(row.get("rejection_reasons") or []),
                ]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "## Per-Run Details",
            "",
            "| Candidate | Seed | mAP@0.5 | Recall | FPR | 2um AP | 4um AP | 10um AP | Missed | Very-long mAP | Failure |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for row in report["per_run"]:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row.get("candidate")),
                    str(row.get("seed")),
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
    parser.add_argument("--output-dir", default="artifacts/segmentation-at-any-hardware-cost/p2_aug_stage3_screening")
    parser.add_argument("--baseline-candidate", default="baseline")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    report = summarize(load_rows(output_dir), args.baseline_candidate)
    write_outputs(output_dir, report)
    print(json.dumps({"status": report["status"], "runs": report["runs"]}, indent=2))


if __name__ == "__main__":
    main()
