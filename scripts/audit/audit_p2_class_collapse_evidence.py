#!/usr/bin/env python3
"""Audit the final P2 class-collapse supplementary evidence bundle."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from p2.final_evidence import audit_final_bundle, render_audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    args = parser.parse_args()
    report = audit_final_bundle(args.bundle)
    (args.bundle / "final_evidence_audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (args.bundle / "FINAL_EVIDENCE_AUDIT.md").write_text(render_audit(report), encoding="utf-8")
    print(json.dumps({"status": report["status"], "passed": report.get("passed"), "total": report.get("total")}))
    if report["status"] != "pass":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
