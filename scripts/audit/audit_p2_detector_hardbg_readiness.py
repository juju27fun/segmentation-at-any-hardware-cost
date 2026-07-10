#!/usr/bin/env python3
"""Audit whether the detector-hardbg P2 screen is ready to launch."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any


REQUIRED_FILES = [
    "scripts/pfcalcul_jupyter_p2_detector_hardbg_screen.sh",
    "scripts/build_background_fpr_confidence_report.py",
    "segmentation-at-any-hardware-cost/scripts/summarization/summarize_p2_detector_hardbg_gate.py",
    "segmentation-at-any-hardware-cost/scripts/summarization/summarize_p2_detector_hardbg_decision.py",
    "segmentation-at-any-hardware-cost/scripts/data/validate_p2_source_preflight.py",
    "segmentation-at-any-hardware-cost/scripts/data/validate_p2_feature_cache_provenance.py",
    "segmentation-at-any-hardware-cost/scripts/data/build_feature_cache.py",
    "segmentation-at-any-hardware-cost/scripts/data/verify_feature_cache.py",
    "segmentation-at-any-hardware-cost/scripts/training/train_p2_detection.py",
    "segmentation-at-any-hardware-cost/scripts/calibration/calibrate_p2_thresholds.py",
    "segmentation-at-any-hardware-cost/scripts/audit/diagnose_p2_run.py",
    "segmentation-at-any-hardware-cost/scripts/summarization/aggregate_p2_runs.py",
    "segmentation-at-any-hardware-cost/scripts/audit/check_gpu_access.py",
    "segmentation-at-any-hardware-cost/configs/p2_v0_tcn_fcos_multimodal.yaml",
    "segmentation-at-any-hardware-cost/configs/p2_augmentation_gain_composition_strong_candidate.yaml",
    "segmentation-at-any-hardware-cost/tests/test_p2_detector_hardbg_gate.py",
    "segmentation-at-any-hardware-cost/tests/test_p2_detector_hardbg_decision.py",
    "segmentation-at-any-hardware-cost/tests/test_p2_source_preflight_validation.py",
    "segmentation-at-any-hardware-cost/tests/test_p2_background_sampling.py",
    "tests/test_p2_detector_hardbg_runner.py",
    "tests/test_background_fpr_confidence_report.py",
]


EXPECTED_OUTPUTS = [
    "jupyter_detector_hardbg_screen_summary.json",
    "summary.csv",
    "leaderboard.md",
    "calibrated_thresholds_detector_hardbg_weight_global_fpr005.json",
    "calibrated_thresholds_detector_hardbg_weight_stress_fpr005.json",
    "augmentation_calibration_summary.json",
    "detector_hardbg_gate_summary.json",
    "detector_hardbg_gate_summary.md",
    "background_fpr_confidence/BACKGROUND_FPR_CONFIDENCE_REPORT.md",
    "background_fpr_confidence/background_fpr_confidence_summary.json",
    "detector_hardbg_decision.json",
    "DETECTOR_HARDBG_DECISION.md",
]


def _wilson_high(successes: int, n: int, z: float = 1.959963984540054) -> float | None:
    if n <= 0:
        return None
    phat = successes / n
    denom = 1.0 + z * z / n
    centre = (phat + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((phat * (1.0 - phat) + z * z / (4.0 * n)) / n) / denom
    return min(1.0, centre + half)


def _max_fp_for_upper_bound(n: int, target_fpr: float) -> int | None:
    if n <= 0:
        return None
    max_ok = None
    for fp in range(n + 1):
        high = _wilson_high(fp, n)
        if high is not None and high <= target_fpr:
            max_ok = fp
        elif max_ok is not None:
            break
    return max_ok


def _count_csv_rows(path: Path) -> int:
    with path.open("r", encoding="utf-8", newline="") as f:
        return sum(1 for _ in csv.DictReader(f))


def _check_path(path: Path, *, kind: str) -> dict[str, Any]:
    return {
        "path": str(path),
        "kind": kind,
        "exists": path.exists(),
        "is_dir": path.is_dir(),
        "is_file": path.is_file(),
    }


def audit(
    root: Path,
    *,
    output_dir: Path,
    stress_manifest: Path,
    hard_source: Path,
    background_source: Path,
    target_fpr: float,
    seeds: list[int],
    candidates: list[str] | None = None,
) -> dict[str, Any]:
    file_checks = [_check_path(root / rel, kind="file") for rel in REQUIRED_FILES]
    source_checks = [
        _check_path(root / hard_source, kind="hard_source"),
        _check_path(root / background_source, kind="background_source"),
        _check_path(root / stress_manifest, kind="stress_manifest"),
    ]
    stress_path = root / stress_manifest
    stress_rows = _count_csv_rows(stress_path) if stress_path.is_file() else 0
    max_fp = _max_fp_for_upper_bound(stress_rows, target_fpr)
    output_contract = [
        {
            "path": str(output_dir / rel),
            "relative_to_output_dir": rel,
        }
        for rel in EXPECTED_OUTPUTS
    ]
    missing_required = [
        row["path"]
        for row in file_checks + source_checks
        if not row["exists"]
    ]
    stress_budget_ok = stress_rows > 0 and max_fp is not None
    return {
        "status": "pass" if not missing_required and stress_budget_ok else "fail",
        "root": str(root),
        "output_dir": str(output_dir),
        "target_fpr": target_fpr,
        "seeds": seeds,
        "candidates": candidates or [
            "bgw2_product",
            "bgw5_product",
            "bgw8_product",
            "bgw5_eventtrain",
        ],
        "required_files": file_checks,
        "source_inputs": source_checks,
        "missing_required": missing_required,
        "stress_manifest": {
            "path": str(stress_manifest),
            "rows": stress_rows,
            "target_fpr": target_fpr,
            "max_false_positive_samples_for_wilson95_pass": max_fp,
            "max_point_fpr_for_wilson95_pass": (max_fp / stress_rows) if stress_rows and max_fp is not None else None,
            "zero_fp_wilson95_high": _wilson_high(0, stress_rows),
        },
        "expected_outputs": output_contract,
        "launch_command": "scripts/pfcalcul_enqueue_jupyter_job.sh command -- 'bash scripts/pfcalcul_jupyter_p2_detector_hardbg_screen.sh'",
        "interpretation": (
            "Ready means source/package contracts are present. It does not prove model quality; "
            "paper-facing promotion still requires detector_hardbg_decision.json status=pass after the GPU run."
        ),
    }


def write_outputs(report: dict[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "detector_hardbg_readiness.json"
    md_path = output_dir / "DETECTOR_HARDBG_READINESS.md"
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    stress = report["stress_manifest"]
    lines = [
        "# Detector Hard-Background Readiness",
        "",
        f"- status: {report['status']}",
        f"- target_fpr: {report['target_fpr']}",
        f"- seeds: {report['seeds']}",
        f"- candidates: {report['candidates']}",
        f"- stress_rows: {stress['rows']}",
        f"- max_fp_for_wilson95_pass: {stress['max_false_positive_samples_for_wilson95_pass']}",
        f"- max_point_fpr_for_wilson95_pass: {stress['max_point_fpr_for_wilson95_pass']}",
        f"- zero_fp_wilson95_high: {stress['zero_fp_wilson95_high']}",
        "",
        "## Missing Required Inputs",
        "",
    ]
    if report["missing_required"]:
        lines.extend(f"- `{path}`" for path in report["missing_required"])
    else:
        lines.append("- None.")
    lines += [
        "",
        "## Expected Remote Outputs",
        "",
    ]
    lines.extend(f"- `{row['path']}`" for row in report["expected_outputs"])
    lines += [
        "",
        "## Launch",
        "",
        f"```bash\n{report['launch_command']}\n```",
        "",
        report["interpretation"],
        "",
    ]
    md_path.write_text("\n".join(lines), encoding="utf-8")


def _parse_seeds(spec: str) -> list[int]:
    return [int(item) for item in spec.replace(",", " ").split() if item.strip()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/segmentation-at-any-hardware-cost/gate_jupyter_detector_hardbg_screen"))
    parser.add_argument("--stress-manifest", type=Path, default=Path("outputs/background_stress_pool_audit_20260709/background_stress_candidates.csv"))
    parser.add_argument("--hard-source", type=Path, default=Path("datasets/processed/particles2snr-f-dual-clean-c1-yolo-3class/v1"))
    parser.add_argument("--background-source", type=Path, default=Path("datasets/processed/noise/v1"))
    parser.add_argument("--target-fpr", type=float, default=0.05)
    parser.add_argument("--seeds", default="7,42,99")
    parser.add_argument(
        "--candidates",
        default="bgw2_product,bgw5_product,bgw8_product,bgw5_eventtrain",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    report = audit(
        root,
        output_dir=args.output_dir,
        stress_manifest=args.stress_manifest,
        hard_source=args.hard_source,
        background_source=args.background_source,
        target_fpr=args.target_fpr,
        seeds=_parse_seeds(args.seeds),
        candidates=[item for item in args.candidates.split(",") if item],
    )
    write_outputs(report, root / args.output_dir)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
