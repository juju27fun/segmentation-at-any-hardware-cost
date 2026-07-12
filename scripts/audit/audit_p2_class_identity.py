#!/usr/bin/env python3
"""Run the P2 Workstream-A correctness and provenance audit."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from p2.class_identity_audit import audit_data_identity, audit_runs, render_markdown, sha256_file


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--factorial-root", type=Path, required=True)
    parser.add_argument("--external-background-manifest", type=Path, required=True)
    parser.add_argument("--stress-calibration", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--trace-per-class", type=int, default=10)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    frozen_inventory = args.factorial_root / "artifact_inventory.sha256"
    before = sha256_file(frozen_inventory)
    data = audit_data_identity(args.source_root, args.cache_root, args.trace_per_class)
    runs = audit_runs(
        args.factorial_root,
        args.cache_root,
        args.external_background_manifest,
        stress_calibration=args.stress_calibration,
    )
    after = sha256_file(frozen_inventory)
    status = "pass" if data["status"] == runs["status"] == "pass" and before == after else "fail"
    report = {
        "schema_version": 1,
        "kind": "p2_class_identity_audit",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "gate_a_decision": (
            "No class-identity, target, checkpoint, threshold-transfer, or external-background wiring defect remains; proceed to Workstream B."
            if status == "pass"
            else "A correctness defect remains. Preserve the frozen bundle, repair and regenerate affected evaluations before proceeding."
        ),
        "inputs": {
            "source_root": str(args.source_root),
            "cache_root": str(args.cache_root),
            "factorial_root": str(args.factorial_root),
            "external_background_manifest": str(args.external_background_manifest),
            "stress_calibration": str(args.stress_calibration) if args.stress_calibration else None,
        },
        "frozen_inventory_sha256_before": before,
        "frozen_inventory_sha256_after": after,
        "frozen_bundle_unchanged": before == after,
        "data_identity": data,
        "run_audit": runs,
    }
    json_path = args.output_dir / "class_identity_audit.json"
    md_path = args.output_dir / "CLASS_IDENTITY_AUDIT.md"
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")
    print(json.dumps({"status": status, "json": str(json_path), "markdown": str(md_path)}))
    if status != "pass":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
