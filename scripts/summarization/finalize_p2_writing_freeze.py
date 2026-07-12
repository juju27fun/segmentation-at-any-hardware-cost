#!/usr/bin/env python3
"""Build the final P2 writing-freeze analysis from frozen evidence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from p2.writing_freeze import build_report, read_csv, write_report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-dir", type=Path, required=True)
    parser.add_argument("--product-calibration", type=Path, required=True)
    parser.add_argument("--raw-calibration", type=Path, required=True)
    parser.add_argument("--raw-stress-calibration", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    report = build_report(
        read_csv(args.audit_dir / "collapse_event_rows.csv"),
        read_csv(args.audit_dir / "background_event_rows.csv"),
        json.loads(args.product_calibration.read_text(encoding="utf-8")),
        json.loads(args.raw_calibration.read_text(encoding="utf-8")),
        json.loads(args.raw_stress_calibration.read_text(encoding="utf-8"))
        if args.raw_stress_calibration else None,
    )
    write_report(report, args.output_dir)
    print(json.dumps({"status": report["status"], "conclusion": report["conclusion"]}))


if __name__ == "__main__":
    main()
