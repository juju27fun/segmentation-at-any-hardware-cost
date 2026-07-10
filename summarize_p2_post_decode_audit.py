#!/usr/bin/env python3
"""Summarize P2 post-decode audit reports."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from P2.p2.post_decode_audit import REASONS


def _load_reports(output_dir: Path) -> list[dict[str, Any]]:
    audit_dir = output_dir / "post_decode_audit"
    reports = []
    for path in sorted(audit_dir.glob("post_decode_*.json")):
        report = json.loads(path.read_text(encoding="utf-8"))
        report["audit_stem"] = path.stem
        reports.append(report)
    return reports


def summarize(output_dir: Path) -> dict[str, Any]:
    reports = _load_reports(output_dir)
    rows = []
    grouped: dict[str, Counter] = defaultdict(Counter)
    for report in reports:
        label = _candidate_label(report)
        rows.append(
            {
                "label": label,
                "run_tag": report.get("run_tag"),
                "n_gt": report.get("n_gt"),
                "recall": report.get("recall_at_operating_threshold"),
                "threshold": report.get("threshold"),
                "event_aux_score_mode": report.get("event_aux_score_mode"),
                "nms_iou": report.get("nms_iou"),
                "topk_per_level": report.get("topk_per_level"),
                "reason_counts": report.get("reason_counts") or {},
            }
        )
        for reason, count in (report.get("reason_counts") or {}).items():
            grouped[label][reason] += int(count)
    candidates = []
    for label, counts in sorted(grouped.items()):
        total = sum(counts.values())
        matched = counts.get("matched_at_operating_threshold", 0)
        candidates.append(
            {
                "label": label,
                "n_gt": int(total),
                "recall": matched / total if total else None,
                "reason_counts": {reason: int(counts.get(reason, 0)) for reason in REASONS},
            }
        )
    return {"status": "ok", "reports": len(reports), "rows": rows, "candidates": candidates}


def _candidate_label(report: dict[str, Any]) -> str:
    stem = str(report.get("audit_stem") or "")
    if "_test_" in stem:
        return stem.split("_test_", 1)[1]
    mode = str(report.get("event_aux_score_mode", "none"))
    nms = str(report.get("nms_iou", "0.5"))
    topk = str(report.get("topk_per_level", "500"))
    return f"mode={mode}|nms={nms}|topk={topk}"


def write_summary(report: dict[str, Any], output_dir: Path) -> dict[str, str]:
    json_path = output_dir / "post_decode_audit_summary.json"
    md_path = output_dir / "post_decode_audit_summary.md"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    lines = [
        "# P2 Post-Decode Audit Summary",
        "",
        f"- reports: {report['reports']}",
        "",
        "| Candidate | n_gt | Recall | "
        + " | ".join(REASONS)
        + " |",
        "|---|---:|---:|"
        + "|".join(["---:"] * len(REASONS))
        + "|",
    ]
    for row in report["candidates"]:
        counts = row["reason_counts"]
        values = [str(counts.get(reason, 0)) for reason in REASONS]
        recall = "NA" if row["recall"] is None else f"{float(row['recall']):.3f}"
        lines.append(f"| {row['label']} | {row['n_gt']} | {recall} | " + " | ".join(values) + " |")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"json": str(json_path), "markdown": str(md_path)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    report = summarize(output_dir)
    paths = write_summary(report, output_dir)
    print(json.dumps({"status": "ok", "paths": paths}, indent=2))


if __name__ == "__main__":
    main()
