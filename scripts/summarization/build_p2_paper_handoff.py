#!/usr/bin/env python3
"""Build corrected P2 paper tables, figures, prose, and stop decision."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from p2.paper_handoff import build_paper_tables, write_manuscript, write_paper_figures, write_root_cause_decision


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-dir", type=Path, required=True)
    parser.add_argument("--factorial-dir", type=Path, required=True)
    parser.add_argument("--gate-a-dir", type=Path, required=True)
    parser.add_argument("--paper-summary", type=Path, required=True)
    parser.add_argument("--writing-freeze", type=Path)
    args = parser.parse_args()
    report = build_paper_tables(
        audit_dir=args.audit_dir,
        factorial_dir=args.factorial_dir,
        gate_a_dir=args.gate_a_dir,
        paper_summary_path=args.paper_summary,
        writing_freeze_path=args.writing_freeze,
    )
    write_paper_figures(report, args.audit_dir)
    write_manuscript(report, args.audit_dir)
    write_root_cause_decision(report, args.audit_dir)
    result = {
        "status": "pass",
        "tables": len(list((args.audit_dir / "paper/tables").glob("*.csv"))),
        "figures": len(list((args.audit_dir / "paper/figures").glob("*.png"))),
        "manuscript_sections": len(list((args.audit_dir / "paper/manuscript").glob("*.md"))),
    }
    (args.audit_dir / "paper_handoff_summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
