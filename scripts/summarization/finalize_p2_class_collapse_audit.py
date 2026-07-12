#!/usr/bin/env python3
"""Finalize P2 class-collapse, representative, and background evidence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from p2.class_collapse_reporting import (
    build_background_report,
    build_root_cause_report,
    read_csv,
    render_representative_examples,
    select_representative_examples,
    write_background_outputs,
    write_representative_summary,
    write_root_cause_outputs,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-dir", type=Path, required=True)
    parser.add_argument("--diagnostics-dir", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--noise-root", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    collapse_dir = args.audit_dir / "class_collapse"
    event_rows = read_csv(collapse_dir / "collapse_event_rows.csv")
    background_rows = read_csv(collapse_dir / "background_event_rows.csv")

    root_cause = build_root_cause_report(event_rows, args.diagnostics_dir)
    write_root_cause_outputs(root_cause, collapse_dir)

    representatives = select_representative_examples(event_rows, background_rows)
    render_representative_examples(representatives, args.audit_dir, args.source_root, args.noise_root)
    write_representative_summary(representatives, args.audit_dir)

    background = build_background_report(background_rows)
    write_background_outputs(background, background_rows, args.audit_dir)

    status = "pass" if root_cause["status"] == background["status"] == "pass" else "fail"
    report = {
        "status": status,
        "root_cause_status": root_cause["status"],
        "background_status": background["status"],
        "representative_examples": len(representatives),
    }
    (args.audit_dir / "workstreams_bcd_summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report))
    if status != "pass":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
