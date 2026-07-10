#!/usr/bin/env python3
"""Gate detector-side hard-background P2 screens for paper-facing promotion."""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _candidate_from_run_tag(run_tag: str) -> tuple[str, int | None]:
    match = re.search(r"jupyter_(?P<label>.+)_s(?P<seed>\d+)(?:_e\d+)?$", run_tag)
    if match:
        return match.group("label"), int(match.group("seed"))
    seed_match = re.search(r"_s(?P<seed>\d+)(?:_e\d+)?$", run_tag)
    return run_tag, int(seed_match.group("seed")) if seed_match else None


def _float_or_none(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _wilson_high(successes: int, n: int, z: float = 1.959963984540054) -> float | None:
    if n <= 0:
        return None
    phat = successes / n
    denom = 1.0 + z * z / n
    centre = (phat + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((phat * (1.0 - phat) + z * z / (4.0 * n)) / n) / denom
    return min(1.0, centre + half)


def _standard_rows(calibration_summary: dict) -> dict[str, dict]:
    rows = {}
    for target in calibration_summary.get("by_target") or []:
        for row in target.get("by_candidate") or []:
            candidate = str(row.get("candidate") or "")
            if candidate.endswith("_global"):
                candidate = candidate[: -len("_global")]
            rows[candidate] = row
    return rows


def _stress_rows(stress_reports: list[dict]) -> dict[str, dict]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for report in stress_reports:
        candidate, seed = _candidate_from_run_tag(str(report.get("run_tag") or ""))
        test = report.get("test_at_threshold") or {}
        val = report.get("val_at_threshold") or {}
        background_samples = int(test.get("background_samples") or 0)
        background_fp_samples = int(test.get("background_fp_samples") or 0)
        grouped[candidate].append(
            {
                "seed": seed,
                "run_tag": report.get("run_tag"),
                "selection_status": report.get("selection_status"),
                "threshold": _float_or_none(report.get("chosen_threshold")),
                "val_background_fpr": _float_or_none(val.get("background_fpr")),
                "background_fpr": _float_or_none(test.get("background_fpr")),
                "background_samples": background_samples,
                "background_fp_samples": background_fp_samples,
                "background_fpr_wilson95_high": _wilson_high(background_fp_samples, background_samples),
                "known_mAP@0.5": _float_or_none(test.get("known_mAP@0.5")),
                "event_recall@0.5": _float_or_none(test.get("event_recall@0.5")),
            }
        )
    out = {}
    for candidate, rows in grouped.items():
        fprs = [row["background_fpr"] for row in rows if row["background_fpr"] is not None]
        maps = [row["known_mAP@0.5"] for row in rows if row["known_mAP@0.5"] is not None]
        recalls = [row["event_recall@0.5"] for row in rows if row["event_recall@0.5"] is not None]
        wilson_highs = [
            row["background_fpr_wilson95_high"]
            for row in rows
            if row["background_fpr_wilson95_high"] is not None
        ]
        seeds = sorted({int(row["seed"]) for row in rows if row["seed"] is not None})
        out[candidate] = {
            "candidate": candidate,
            "runs": len(rows),
            "seeds": seeds,
            "rows": rows,
            "background_fpr_mean": _mean(fprs),
            "background_fpr_max": max(fprs) if fprs else None,
            "background_fpr_wilson95_high_max": max(wilson_highs) if wilson_highs else None,
            "known_mAP@0.5_mean": _mean(maps),
            "event_recall@0.5_mean": _mean(recalls),
            "selection_statuses": sorted({str(row["selection_status"]) for row in rows}),
        }
    return out


def _candidate_gate(
    *,
    candidate: str,
    standard: dict | None,
    stress: dict | None,
    stress_baseline: dict | None,
    expected_seeds: list[int],
    max_background_fpr: float,
    min_metric_gain: float,
) -> dict:
    gates = []

    gates.append(
        {
            "gate": "standard_candidate_present",
            "pass": standard is not None,
            "value": standard is not None,
            "required": "true",
        }
    )
    gates.append(
        {
            "gate": "standard_promoted",
            "pass": bool((standard or {}).get("promoted")),
            "value": bool((standard or {}).get("promoted")),
            "required": "true",
        }
    )
    gates.append(
        {
            "gate": "standard_diagnostics_complete",
            "pass": bool((standard or {}).get("diagnostics_complete")),
            "value": bool((standard or {}).get("diagnostics_complete")),
            "required": "true",
        }
    )

    standard_seeds = sorted(int(seed) for seed in (standard or {}).get("seeds", []) if seed is not None)
    missing_standard = [seed for seed in expected_seeds if seed not in standard_seeds]
    gates.append(
        {
            "gate": "standard_expected_seeds",
            "pass": not missing_standard,
            "value": missing_standard,
            "required": "[]",
        }
    )

    standard_fpr_max = _float_or_none((standard or {}).get("background_fpr_max"))
    gates.append(
        {
            "gate": "standard_background_fpr_max",
            "pass": standard_fpr_max is not None and standard_fpr_max <= max_background_fpr,
            "value": standard_fpr_max,
            "required": f"<= {max_background_fpr}",
        }
    )

    gates.append(
        {
            "gate": "stress_candidate_present",
            "pass": stress is not None,
            "value": stress is not None,
            "required": "true",
        }
    )
    gates.append(
        {
            "gate": "stress_baseline_present",
            "pass": stress_baseline is not None,
            "value": stress_baseline is not None,
            "required": "true",
        }
    )
    stress_seeds = sorted(int(seed) for seed in (stress or {}).get("seeds", []) if seed is not None)
    missing_stress = [seed for seed in expected_seeds if seed not in stress_seeds]
    gates.append(
        {
            "gate": "stress_expected_seeds",
            "pass": not missing_stress,
            "value": missing_stress,
            "required": "[]",
        }
    )
    stress_fpr_max = _float_or_none((stress or {}).get("background_fpr_max"))
    gates.append(
        {
            "gate": "stress_background_fpr_max",
            "pass": stress_fpr_max is not None and stress_fpr_max <= max_background_fpr,
            "value": stress_fpr_max,
            "required": f"<= {max_background_fpr}",
        }
    )
    stress_fpr_upper95 = _float_or_none((stress or {}).get("background_fpr_wilson95_high_max"))
    gates.append(
        {
            "gate": "stress_background_fpr_wilson95_high_max",
            "pass": stress_fpr_upper95 is not None and stress_fpr_upper95 <= max_background_fpr,
            "value": stress_fpr_upper95,
            "required": f"<= {max_background_fpr}",
        }
    )
    gates.append(
        {
            "gate": "stress_fpr_constrained",
            "pass": stress is not None and all(status == "fpr_constrained" for status in stress.get("selection_statuses", [])),
            "value": (stress or {}).get("selection_statuses"),
            "required": "all fpr_constrained",
        }
    )
    stress_map = _float_or_none((stress or {}).get("known_mAP@0.5_mean"))
    baseline_stress_map = _float_or_none((stress_baseline or {}).get("known_mAP@0.5_mean"))
    map_delta = None if stress_map is None or baseline_stress_map is None else stress_map - baseline_stress_map
    gates.append(
        {
            "gate": "stress_map_gain",
            "pass": map_delta is not None and map_delta >= min_metric_gain,
            "value": map_delta,
            "required": f">= {min_metric_gain}",
        }
    )
    stress_recall = _float_or_none((stress or {}).get("event_recall@0.5_mean"))
    baseline_stress_recall = _float_or_none((stress_baseline or {}).get("event_recall@0.5_mean"))
    recall_delta = None if stress_recall is None or baseline_stress_recall is None else stress_recall - baseline_stress_recall
    gates.append(
        {
            "gate": "stress_recall_gain",
            "pass": recall_delta is not None and recall_delta >= min_metric_gain,
            "value": recall_delta,
            "required": f">= {min_metric_gain}",
        }
    )

    return {
        "candidate": candidate,
        "status": "pass" if all(gate["pass"] for gate in gates) else "fail",
        "standard": standard,
        "stress": stress,
        "gates": gates,
        "failed_gates": [gate["gate"] for gate in gates if not gate["pass"]],
    }


def summarize(
    output_dir: Path,
    *,
    candidates: list[str],
    baseline_candidate: str,
    expected_seeds: list[int],
    max_background_fpr: float,
    min_metric_gain: float,
) -> dict:
    calibration_path = output_dir / "augmentation_calibration_summary.json"
    stress_path = output_dir / "calibrated_thresholds_detector_hardbg_stress_fpr005.json"
    standard_by_candidate = _standard_rows(_load_json(calibration_path)) if calibration_path.is_file() else {}
    stress_by_candidate = _stress_rows(_load_json(stress_path)) if stress_path.is_file() else {}
    stress_baseline = stress_by_candidate.get(baseline_candidate)
    candidate_reports = [
        _candidate_gate(
            candidate=candidate,
            standard=standard_by_candidate.get(candidate),
            stress=stress_by_candidate.get(candidate),
            stress_baseline=stress_baseline,
            expected_seeds=expected_seeds,
            max_background_fpr=max_background_fpr,
            min_metric_gain=min_metric_gain,
        )
        for candidate in candidates
    ]
    passed = [row for row in candidate_reports if row["status"] == "pass"]
    return {
        "status": "pass" if passed else "fail",
        "output_dir": str(output_dir),
        "baseline_candidate": baseline_candidate,
        "max_background_fpr": float(max_background_fpr),
        "min_metric_gain": float(min_metric_gain),
        "expected_seeds": expected_seeds,
        "candidates": candidate_reports,
        "promoted_candidates": [row["candidate"] for row in passed],
        "artifacts": {
            "standard_calibration_summary": str(calibration_path),
            "stress_calibration": str(stress_path),
        },
    }


def write_outputs(output_dir: Path, report: dict) -> None:
    json_path = output_dir / "detector_hardbg_gate_summary.json"
    md_path = output_dir / "detector_hardbg_gate_summary.md"
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# Detector Hard-Background Gate",
        "",
        f"- status: {report['status']}",
        f"- baseline_candidate: {report['baseline_candidate']}",
        f"- max_background_fpr: {report['max_background_fpr']}",
        f"- min_metric_gain: {report['min_metric_gain']}",
        f"- expected_seeds: {report['expected_seeds']}",
        f"- promoted_candidates: {report['promoted_candidates']}",
        "",
        "| Candidate | Status | Standard max FPR | Stress max FPR | Stress max upper95 FPR | Failed gates |",
        "|---|---|---:|---:|---:|---|",
    ]
    for row in report["candidates"]:
        standard = row.get("standard") or {}
        stress = row.get("stress") or {}
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["candidate"]),
                    str(row["status"]),
                    _fmt(standard.get("background_fpr_max")),
                    _fmt(stress.get("background_fpr_max")),
                    _fmt(stress.get("background_fpr_wilson95_high_max")),
                    ", ".join(row.get("failed_gates") or []) or "-",
                ]
            )
            + " |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _fmt(value: Any) -> str:
    value = _float_or_none(value)
    return "-" if value is None else f"{value:.4f}"


def _parse_ints(spec: str) -> list[int]:
    return [int(item) for item in str(spec).split(",") if item.strip()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--candidates", default="bgw5_product,bgw8_product,bgw5_eventtrain")
    parser.add_argument("--baseline-candidate", default="bgw2_product")
    parser.add_argument("--expected-seeds", default="7,42,99")
    parser.add_argument("--max-background-fpr", type=float, default=0.05)
    parser.add_argument("--min-metric-gain", type=float, default=0.005)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    candidates = [item.strip() for item in str(args.candidates).split(",") if item.strip()]
    report = summarize(
        output_dir,
        candidates=candidates,
        baseline_candidate=args.baseline_candidate,
        expected_seeds=_parse_ints(args.expected_seeds),
        max_background_fpr=args.max_background_fpr,
        min_metric_gain=args.min_metric_gain,
    )
    write_outputs(output_dir, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
