#!/usr/bin/env python3
"""Summarize calibrated fixed-FPR sweeps for P2 augmentation candidates."""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from scripts.summarization.summarize_p2_augmentation_screening import (
    _class_ap,
    _duration_map,
    _mean,
    _metric,
    _run_parts,
    _tide_count,
)


FPR_RE = re.compile(r"fpr(?P<digits>\d+)$")


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _fpr_from_suffix(suffix: str) -> float:
    match = FPR_RE.search(suffix)
    if not match:
        raise ValueError(f"Cannot infer FPR target from suffix: {suffix}")
    digits = match.group("digits")
    denominator = 10 ** max(2, len(digits) - 1)
    return int(digits) / denominator


def _suffix_from_path(path: Path, prefix: str) -> str:
    stem = path.stem
    if not stem.startswith(prefix):
        raise ValueError(f"{path} does not start with {prefix}")
    return stem[len(prefix):]


def _diagnostic_path(output_dir: Path, run_tag: str, suffix: str) -> Path:
    return output_dir / "diagnostics" / f"diagnostics_{run_tag}{suffix}_test.json"


def load_rows(output_dir: Path, calibration_glob: str) -> list[dict]:
    rows: list[dict] = []
    prefix = "calibrated_thresholds_"
    for path in sorted(output_dir.glob(calibration_glob)):
        suffix = _suffix_from_path(path, prefix)
        target_fpr = _fpr_from_suffix(suffix)
        for report in _load_json(path):
            run_tag = str(report["run_tag"])
            candidate, seed = _run_parts(run_tag)
            if "duration" in suffix:
                candidate = f"{candidate}_duration_calibrated"
            elif "global" in suffix:
                candidate = f"{candidate}_global"
            test = report.get("test_at_threshold") or {}
            val = report.get("val_at_threshold") or {}
            diagnostic_path = _diagnostic_path(output_dir, run_tag, f"_{suffix}")
            diagnostic = _load_json(diagnostic_path) if diagnostic_path.is_file() else None
            rows.append(
                {
                    "target_fpr": target_fpr,
                    "calibration_suffix": suffix,
                    "candidate": candidate,
                    "seed": seed,
                    "run_tag": run_tag,
                    "selection_status": report.get("selection_status"),
                    "threshold": report.get("chosen_threshold"),
                    "diagnostic_available": diagnostic is not None,
                    "val_background_fpr": _metric(val, "background_fpr"),
                    "known_mAP@0.5": _metric(test, "known_mAP@0.5"),
                    "event_AP@0.5": _metric(test, "event_AP@0.5"),
                    "event_recall@0.5": _metric(test, "event_recall@0.5"),
                    "background_fpr": _metric(test, "background_fpr"),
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
    rows.sort(
        key=lambda row: (
            float(row["target_fpr"]),
            str(row["candidate"]),
            int(row["seed"] or -1),
        )
    )
    return rows


def summarize(rows: list[dict], baseline_candidate: str = "baseline") -> dict:
    grouped: dict[tuple[float, str], list[dict]] = defaultdict(list)
    for row in rows:
        grouped[(float(row["target_fpr"]), str(row["candidate"]))].append(row)

    by_target = []
    promoted = []
    for target_fpr in sorted({float(row["target_fpr"]) for row in rows}):
        baseline = _aggregate(
            target_fpr,
            baseline_candidate,
            grouped.get((target_fpr, baseline_candidate), []),
            baseline=None,
        )
        candidates = []
        for candidate in sorted({name for target, name in grouped if target == target_fpr}):
            row = _aggregate(
                target_fpr,
                candidate,
                grouped[(target_fpr, candidate)],
                baseline=baseline,
            )
            if candidate == baseline_candidate:
                row["promoted"] = False
                row["rejection_reasons"] = ["reference"]
            candidates.append(row)
            if row.get("promoted"):
                promoted.append(row)
        by_target.append(
            {
                "target_fpr": target_fpr,
                "baseline_candidate": baseline_candidate,
                "by_candidate": candidates,
            }
        )

    return {
        "status": "ok" if rows else "missing",
        "runs": len(rows),
        "baseline_candidate": baseline_candidate,
        "per_run": rows,
        "by_target": by_target,
        "promoted_candidates": promoted,
    }


def _aggregate(
    target_fpr: float,
    candidate: str,
    rows: list[dict],
    baseline: dict | None,
) -> dict:
    out: dict[str, Any] = {
        "target_fpr": target_fpr,
        "candidate": candidate,
        "runs": len(rows),
    }
    seeds = sorted({int(row["seed"]) for row in rows if row.get("seed") is not None})
    out["seeds"] = seeds
    metric_keys = (
        "threshold",
        "val_background_fpr",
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
    out["selection_statuses"] = sorted({str(row.get("selection_status")) for row in rows})
    out["dominant_failures"] = sorted(
        {str(row.get("dominant_failure")) for row in rows if row.get("dominant_failure")}
    )
    out["promoted"] = _promoted(out, baseline)
    out["rejection_reasons"] = _rejection_reasons(out, baseline)
    return out


def _promoted(row: dict, baseline: dict | None) -> bool:
    return not _rejection_reasons(row, baseline)


def _rejection_reasons(row: dict, baseline: dict | None) -> list[str]:
    if baseline is None or row["candidate"] == baseline.get("candidate"):
        return []
    reasons = []
    target_fpr = float(row["target_fpr"])
    map_mean = row.get("known_mAP@0.5_mean")
    recall_mean = row.get("event_recall@0.5_mean")
    fpr_mean = row.get("background_fpr_mean")
    fpr_max = row.get("background_fpr_max", fpr_mean)
    missed_mean = row.get("event_missed_mean")
    very_long_mean = row.get("very_long_mAP@0.5_mean")
    base_map = baseline.get("known_mAP@0.5_mean")
    base_recall = baseline.get("event_recall@0.5_mean")
    base_missed = baseline.get("event_missed_mean")
    base_very_long = baseline.get("very_long_mAP@0.5_mean")
    if not row.get("diagnostics_complete"):
        reasons.append("missing_diagnostics")
    if row.get("runs") != baseline.get("runs"):
        reasons.append("seed_count_mismatch")
    if any(status != "fpr_constrained" for status in row.get("selection_statuses", [])):
        reasons.append("no_feasible_val_threshold")
    if fpr_mean is None or fpr_max is None or fpr_max > target_fpr + 1e-12:
        reasons.append("test_fpr_above_target")
    if map_mean is None or recall_mean is None or base_map is None or base_recall is None:
        reasons.append("missing_map_or_recall")
    else:
        if map_mean < base_map + 0.005:
            reasons.append("no_map_gain")
        if recall_mean < base_recall + 0.005:
            reasons.append("no_recall_gain")
    if missed_mean is None or base_missed is None:
        reasons.append("missing_missed_events")
    elif missed_mean > base_missed - 1.0:
        reasons.append("no_missed_event_gain")
    if very_long_mean is None or base_very_long is None:
        reasons.append("missing_very_long_map")
    elif very_long_mean < base_very_long + 0.005:
        reasons.append("no_very_long_map_gain")
    return reasons


def write_outputs(output_dir: Path, report: dict) -> None:
    (output_dir / "augmentation_calibration_summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    _write_csv(output_dir / "augmentation_calibration_summary.csv", report["per_run"])
    _write_markdown(output_dir / "augmentation_calibration_summary.md", report)


def _write_csv(path: Path, rows: list[dict]) -> None:
    fields = [
        "target_fpr",
        "candidate",
        "seed",
        "selection_status",
        "threshold",
        "known_mAP@0.5",
        "event_recall@0.5",
        "background_fpr",
        "event_missed",
        "very_long_mAP@0.5",
        "ap_2um",
        "ap_4um",
        "ap_10um",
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
        "# P2 Augmentation Calibration Summary",
        "",
        f"- status: {report['status']}",
        f"- runs: {report['runs']}",
        f"- baseline_candidate: {report['baseline_candidate']}",
        "",
    ]
    for target in report["by_target"]:
        lines.extend(
            [
                f"## Target FPR <= {target['target_fpr']:.2f}",
                "",
                "| Candidate | Runs | Threshold mean | mAP@0.5 mean | Recall mean | Test FPR mean | Missed mean | Very-long mAP mean | Promoted | Rejection reasons |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---|---|",
            ]
        )
        for row in target["by_candidate"]:
            lines.append(
                "| "
                + " | ".join(
                    [
                        str(row["candidate"]),
                        str(row["runs"]),
                        _fmt(row.get("threshold_mean")),
                        _fmt(row.get("known_mAP@0.5_mean")),
                        _fmt(row.get("event_recall@0.5_mean")),
                        _fmt(row.get("background_fpr_mean")),
                        _fmt(row.get("event_missed_mean")),
                        _fmt(row.get("very_long_mAP@0.5_mean")),
                        "yes" if row.get("promoted") else "no",
                        ", ".join(row.get("rejection_reasons") or []),
                    ]
                )
                + " |"
            )
        lines.append("")
    lines.extend(
        [
            "## Per-Run Details",
            "",
            "| Target FPR | Candidate | Seed | Status | Threshold | mAP@0.5 | Recall | Test FPR | Missed | Very-long mAP | Failure |",
            "|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for row in report["per_run"]:
        lines.append(
            "| "
            + " | ".join(
                [
                    f"{float(row['target_fpr']):.2f}",
                    str(row.get("candidate")),
                    str(row.get("seed")),
                    str(row.get("selection_status")),
                    _fmt(row.get("threshold")),
                    _fmt(row.get("known_mAP@0.5")),
                    _fmt(row.get("event_recall@0.5")),
                    _fmt(row.get("background_fpr")),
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
    parser.add_argument(
        "--calibration-glob",
        default="calibrated_thresholds_stage3_fpr*.json",
    )
    parser.add_argument("--baseline-candidate", default="baseline")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    report = summarize(load_rows(output_dir, args.calibration_glob), args.baseline_candidate)
    write_outputs(output_dir, report)
    print(json.dumps({"status": report["status"], "runs": report["runs"]}, indent=2))


if __name__ == "__main__":
    main()
