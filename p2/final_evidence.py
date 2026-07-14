"""Fail-closed audit for the superseded 2026-07-12 P2 evidence bundle."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def audit_final_bundle(root: Path) -> dict[str, Any]:
    """Reject the legacy bundle and direct callers to the corrected freeze."""

    present = [
        name
        for name in (
            "run.json",
            "background_failures_by_run.csv",
            "ROOT_CAUSE_DECISION.md",
        )
        if (root / name).is_file()
    ]
    return {
        "status": "fail",
        "passed": 0,
        "total": 1,
        "checks": [
            {
                "name": "legacy_bundle_superseded",
                "status": "fail",
                "detail": {
                    "present_legacy_markers": present,
                    "missing": [
                        name
                        for name in ("run.json", "background_failures_by_run.csv", "ROOT_CAUSE_DECISION.md")
                        if name not in present
                    ],
                    "reason": "305-row stress pool overlaps cache train/validation/test content",
                    "replacement": "p2_writing_freeze_corrected_20260713",
                },
            }
        ],
    }


def render_audit(report: dict[str, Any]) -> str:
    lines = [
        "# P2 Legacy Evidence Audit",
        "",
        f"Status: **{report['status']}**",
        "",
        "The 2026-07-12 evidence workflow is superseded and must not be used for publication.",
        "",
        "| Check | Status | Detail |",
        "|---|---|---|",
    ]
    for item in report["checks"]:
        detail = json.dumps(item["detail"], sort_keys=True).replace("|", "\\|")
        lines.append(f"| {item['name']} | {item['status']} | {detail} |")
    return "\n".join(lines) + "\n"
