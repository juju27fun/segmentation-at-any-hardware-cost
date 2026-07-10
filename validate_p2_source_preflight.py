#!/usr/bin/env python3
"""Validate the P2 hard-C1 source preflight with an explicit warning allowlist."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


DEFAULT_ALLOWED_WARNING_CODES = {"dataset.missing_class_audit"}
REQUIRED_SPLITS = ("train", "val", "test")
REQUIRED_EVENT_CLASSES = ("2um", "4um", "10um")


def validate_source_preflight(
    report: dict[str, Any],
    *,
    allowed_warning_codes: set[str] | None = None,
) -> dict[str, Any]:
    """Require clean source structure while allowing declared metadata gaps."""
    allowed = set(allowed_warning_codes or DEFAULT_ALLOWED_WARNING_CODES)
    failures: list[str] = []
    issues = report.get("issues")
    if not isinstance(issues, list):
        failures.append("preflight issues must be a list")
        issues = []

    observed_codes = {
        str(issue.get("code"))
        for issue in issues
        if isinstance(issue, dict) and issue.get("code") is not None
    }
    unexpected_codes = sorted(observed_codes - allowed)
    if unexpected_codes:
        failures.append(f"unexpected preflight issue codes: {unexpected_codes}")
    if report.get("status") == "fail":
        failures.append("source preflight status is fail")
    if report.get("dataset_kind") != "single_segment":
        failures.append("source dataset_kind must be single_segment")

    dataset_report = (report.get("reports") or {}).get("dataset") or {}
    split_reports = dataset_report.get("splits") or {}
    split_summary: dict[str, Any] = {}
    aggregate_class_labels = {name: 0 for name in REQUIRED_EVENT_CLASSES}

    for split in REQUIRED_SPLITS:
        split_report = split_reports.get(split)
        if not isinstance(split_report, dict):
            failures.append(f"missing split report: {split}")
            continue
        measured = split_report.get("counts_measured") or {}
        summary = {
            "counts_match": split_report.get("counts_match"),
            "signals": measured.get("signals"),
            "labels": measured.get("labels"),
            "event_rows": measured.get("event_rows"),
            "invalid_label_rows": measured.get("invalid_label_rows"),
            "wide_labels": measured.get("wide_labels"),
            "missing_label_files": measured.get("missing_label_files"),
            "orphan_label_files": measured.get("orphan_label_files"),
        }
        split_summary[split] = summary

        if split_report.get("counts_match") is not True:
            failures.append(f"{split}: declared and measured counts differ")
        signals = measured.get("signals")
        labels = measured.get("labels")
        total = measured.get("total")
        if not isinstance(signals, int) or signals <= 0:
            failures.append(f"{split}: no measured signals")
        if labels != signals or total != signals:
            failures.append(f"{split}: signal/label/total counts are inconsistent")
        for field in (
            "invalid_label_rows",
            "wide_labels",
            "missing_label_files",
            "orphan_label_files",
        ):
            if measured.get(field) != 0:
                failures.append(f"{split}: {field} must be zero")
        if not isinstance(measured.get("event_rows"), int) or measured["event_rows"] <= 0:
            failures.append(f"{split}: no event labels measured")

        label_quality = measured.get("label_quality_by_class") or {}
        unknown = label_quality.get("unknown") or {}
        if unknown.get("total", 0) != 0:
            failures.append(f"{split}: unknown class labels are present")
        for class_name in REQUIRED_EVENT_CLASSES:
            class_total = (label_quality.get(class_name) or {}).get("total", 0)
            if isinstance(class_total, int):
                aggregate_class_labels[class_name] += class_total

    for class_name, total in aggregate_class_labels.items():
        if total <= 0:
            failures.append(f"no labels measured for required class {class_name}")

    return {
        "status": "pass" if not failures else "fail",
        "preflight_status": report.get("status"),
        "dataset": report.get("dataset"),
        "allowed_warning_codes": sorted(allowed),
        "observed_issue_codes": sorted(observed_codes),
        "unexpected_issue_codes": unexpected_codes,
        "split_summary": split_summary,
        "aggregate_class_labels": aggregate_class_labels,
        "failures": failures,
        "interpretation": (
            "Pass means source files, labels, counts, and required classes are structurally clean. "
            "Allowed metadata warnings remain disclosed and are not evidence of measured "
            "class-level tracking quality."
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight-json", type=Path, required=True)
    parser.add_argument("--json-out", type=Path, required=True)
    parser.add_argument(
        "--allow-warning-code",
        action="append",
        default=[],
        help="Allowed issue code; may be repeated. Defaults to dataset.missing_class_audit.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = json.loads(args.preflight_json.read_text(encoding="utf-8"))
    allowed = set(args.allow_warning_code) or DEFAULT_ALLOWED_WARNING_CODES
    result = validate_source_preflight(report, allowed_warning_codes=allowed)
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0 if result["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
