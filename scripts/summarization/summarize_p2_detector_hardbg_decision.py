#!/usr/bin/env python3
"""Write a paper-facing decision note for detector hard-background screens."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _variant_for_candidate(candidate: str) -> str:
    return f"detector_hardbg_{candidate}"


def _candidate_confidence_rows(confidence: dict[str, Any] | None, candidate: str) -> list[dict[str, Any]]:
    if not confidence:
        return []
    variant = _variant_for_candidate(candidate)
    return [
        row
        for row in confidence.get("summary", [])
        if row.get("pipeline") == "P2" and row.get("variant") == variant
    ]


def _gate_candidates(gate: dict[str, Any] | None) -> list[dict[str, Any]]:
    return list((gate or {}).get("candidates") or [])


def _recommendations(decision: str, failed_gates: dict[str, list[str]], risky_candidates: list[str]) -> list[str]:
    if decision == "promote_to_evidence_gate_preflight":
        return [
            "Run CUDA preflight and then the full P2 evidence gate with this detector-hardbg candidate.",
            "Carry forward the detector-hardbg gate summary and confidence report as evidence artifacts.",
        ]
    if decision == "hold_for_fpr_uncertainty":
        return [
            "Increase or repair the external background-stress sample coverage before promotion.",
            f"Do not promote candidates with unresolved upper-bound FPR risk: {', '.join(risky_candidates)}.",
        ]
    if decision == "reject_current_screen":
        recs = ["Do not run the full evidence gate for this detector-hardbg screen."]
        fpr_failed = any(
            gate
            in {
                "standard_background_fpr_max",
                "stress_background_fpr_max",
                "stress_background_fpr_wilson95_high_max",
                "stress_fpr_constrained",
            }
            for gates in failed_gates.values()
            for gate in gates
        )
        metric_failed = any(
            gate in {"standard_promoted", "stress_map_gain", "stress_recall_gain"}
            for gates in failed_gates.values()
            for gate in gates
        )
        if fpr_failed:
            recs.append("If continuing this branch, increase hard-background exposure or add detector-side background suppression before retesting.")
        if metric_failed:
            recs.append("If FPR is controlled but metrics do not beat the declared baseline, abandon the tested weighting/eventtrain variant and test a different detector-side mechanism.")
        if not fpr_failed and not metric_failed:
            recs.append("Repair missing artifacts or seed coverage before interpreting the screen.")
        return recs
    return ["Run the detector-hardbg screen before making a promotion decision."]


def summarize(output_dir: Path) -> dict[str, Any]:
    gate_path = output_dir / "detector_hardbg_gate_summary.json"
    confidence_path = output_dir / "background_fpr_confidence" / "background_fpr_confidence_summary.json"
    gate = _load_json(gate_path)
    confidence = _load_json(confidence_path)

    promoted = list((gate or {}).get("promoted_candidates") or [])
    failed_gates = {
        str(row.get("candidate")): list(row.get("failed_gates") or [])
        for row in _gate_candidates(gate)
        if row.get("failed_gates")
    }
    confidence_by_candidate = {
        candidate: _candidate_confidence_rows(confidence, candidate)
        for candidate in promoted
    }
    missing_confidence = [
        candidate for candidate, rows in confidence_by_candidate.items() if not rows
    ]
    risky_candidates = sorted(
        {
            candidate
            for candidate, rows in confidence_by_candidate.items()
            for row in rows
            if row.get("risk_label") != "upper95_all_pass"
        }
        | set(missing_confidence)
    )

    if not gate:
        decision = "missing_screen_artifacts"
    elif gate.get("status") != "pass" or not promoted:
        decision = "reject_current_screen"
    elif not confidence:
        decision = "hold_for_fpr_uncertainty"
        risky_candidates = promoted
    elif risky_candidates:
        decision = "hold_for_fpr_uncertainty"
    else:
        decision = "promote_to_evidence_gate_preflight"

    return {
        "status": "pass" if decision == "promote_to_evidence_gate_preflight" else "fail",
        "decision": decision,
        "output_dir": str(output_dir),
        "promoted_candidates": promoted,
        "failed_gates": failed_gates,
        "risky_candidates": risky_candidates,
        "confidence_by_candidate": confidence_by_candidate,
        "recommendations": _recommendations(decision, failed_gates, risky_candidates),
        "artifacts": {
            "gate_summary": str(gate_path),
            "confidence_summary": str(confidence_path),
        },
    }


def write_outputs(output_dir: Path, report: dict[str, Any]) -> None:
    json_path = output_dir / "detector_hardbg_decision.json"
    md_path = output_dir / "DETECTOR_HARDBG_DECISION.md"
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# Detector Hard-Background Decision",
        "",
        f"- status: {report['status']}",
        f"- decision: {report['decision']}",
        f"- promoted_candidates: {report['promoted_candidates']}",
        f"- risky_candidates: {report['risky_candidates']}",
        "",
        "## Failed Gates",
        "",
    ]
    if report["failed_gates"]:
        for candidate, gates in report["failed_gates"].items():
            lines.append(f"- `{candidate}`: {', '.join(gates)}")
    else:
        lines.append("- None.")
    lines += [
        "",
        "## Recommendations",
        "",
    ]
    lines.extend(f"- {item}" for item in report["recommendations"])
    lines += [
        "",
        "## Artifacts",
        "",
        f"- `{report['artifacts']['gate_summary']}`",
        f"- `{report['artifacts']['confidence_summary']}`",
        "",
    ]
    md_path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = summarize(args.output_dir)
    write_outputs(args.output_dir, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
