#!/usr/bin/env python3
"""Write a focused pass/fail report for a selected P2 DCR candidate."""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path


def _load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _find_row(rows: list[dict], source: str, candidate: str) -> dict | None:
    matches = [row for row in rows if row.get("source") == source and row.get("candidate") == candidate]
    return matches[0] if matches else None


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _reference_from_rows(rows: list[dict], source: str) -> dict | None:
    source_rows = [row for row in rows if row.get("source") == source]
    if not source_rows:
        return None
    out = {"source": source, "candidate": "reference_group", "runs": len(source_rows)}
    for key in (
        "known_mAP@0.5",
        "event_recall@0.5",
        "known_cls_errors",
        "very_long_mAP@0.5",
    ):
        values = [float(row[f"{key}_mean"]) for row in source_rows if row.get(f"{key}_mean") is not None]
        out[f"{key}_mean"] = _mean(values)
    fprs = [float(row["background_fpr_max"]) for row in source_rows if row.get("background_fpr_max") is not None]
    out["background_fpr_max"] = max(fprs) if fprs else None
    return out


def _delta(candidate: dict | None, reference: dict | None) -> dict:
    if not candidate or not reference:
        return {}
    out = {}
    for key in (
        "known_mAP@0.5_mean",
        "event_recall@0.5_mean",
        "known_cls_errors_mean",
        "very_long_mAP@0.5_mean",
        "background_fpr_max",
    ):
        if candidate.get(key) is not None and reference.get(key) is not None:
            out[key] = float(candidate[key]) - float(reference[key])
    return out


def _gate(name: str, passed: bool, value, required: str) -> dict:
    return {"gate": name, "pass": bool(passed), "value": value, "required": required}


def summarize(args: argparse.Namespace) -> dict:
    output_dir = Path(args.output_dir)
    summary_path = Path(args.summary_json) if args.summary_json else output_dir / "p2_dcr_tuning_summary.json"
    summary = _load_json(summary_path)
    rows = summary.get("by_architecture") or []
    candidate = _find_row(rows, "dcr", args.candidate)
    reference = _reference_from_rows(rows, args.reference_source)
    delta = _delta(candidate, reference)
    gpu_preflight = Path(args.gpu_preflight_json) if args.gpu_preflight_json else None
    gpu_preflight_present = gpu_preflight is not None and gpu_preflight.is_file()
    max_fpr = float(args.max_background_fpr)
    gates = [
        _gate("gpu_preflight", gpu_preflight_present, str(gpu_preflight) if gpu_preflight else None, "present"),
        _gate("candidate_present", candidate is not None, candidate is not None, "true"),
        _gate(
            "all_expected_seeds",
            candidate is not None and not candidate.get("missing_seeds"),
            candidate.get("missing_seeds") if candidate else None,
            "[]",
        ),
        _gate(
            "max_background_fpr",
            candidate is not None and (candidate.get("background_fpr_max") or 1.0) <= max_fpr,
            candidate.get("background_fpr_max") if candidate else None,
            f"<= {max_fpr}",
        ),
        _gate(
            "mean_map_improves",
            bool(delta) and delta.get("known_mAP@0.5_mean", 0.0) > 0.0,
            delta.get("known_mAP@0.5_mean"),
            "> 0",
        ),
        _gate(
            "mean_recall_not_regressed",
            bool(delta) and delta.get("event_recall@0.5_mean", -1.0) >= 0.0,
            delta.get("event_recall@0.5_mean"),
            ">= 0",
        ),
        _gate(
            "class_errors_reduce",
            bool(delta) and delta.get("known_cls_errors_mean", 1.0) < 0.0,
            delta.get("known_cls_errors_mean"),
            "< 0",
        ),
        _gate(
            "seed_gap_controlled",
            candidate is not None and (candidate.get("seed_gap_known_mAP@0.5") or 1.0) <= float(args.max_seed_gap),
            candidate.get("seed_gap_known_mAP@0.5") if candidate else None,
            f"<= {float(args.max_seed_gap)}",
        ),
        _gate(
            "very_long_map_improves",
            bool(delta) and delta.get("very_long_mAP@0.5_mean", 0.0) > 0.0,
            delta.get("very_long_mAP@0.5_mean"),
            "> 0",
        ),
    ]
    report = {
        "status": "pass" if all(row["pass"] for row in gates) else "fail",
        "hostname": platform.node(),
        "output_dir": str(output_dir),
        "summary_json": str(summary_path),
        "gpu_preflight_json": str(gpu_preflight) if gpu_preflight else None,
        "candidate_name": args.candidate,
        "candidate": candidate,
        "reference": reference,
        "delta_vs_reference": delta,
        "gates": gates,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "dcr_candidate_gate_summary.json"
    md_path = output_dir / "dcr_candidate_gate_summary.md"
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _write_markdown(md_path, report)
    print(json.dumps({"status": report["status"], "candidate": candidate, "delta_vs_reference": delta}, indent=2))
    return report


def _write_markdown(path: Path, report: dict) -> None:
    lines = [
        "# P2 DCR Candidate Gate",
        "",
        f"- status: {report['status']}",
        f"- hostname: {report['hostname']}",
        f"- candidate: {report['candidate_name']}",
        f"- output_dir: {report['output_dir']}",
        "",
        "## Gates",
        "",
        "| Gate | Pass | Value | Required |",
        "|---|---:|---:|---|",
    ]
    for row in report["gates"]:
        lines.append(f"| {row['gate']} | {row['pass']} | {row['value']} | {row['required']} |")
    lines.extend(
        [
            "",
            "## Delta vs Reference",
            "",
            "```json",
            json.dumps(report["delta_vs_reference"], indent=2),
            "```",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="artifacts/segmentation-at-any-hardware-cost/p2_dcr_candidate_gate")
    parser.add_argument("--summary-json", default=None)
    parser.add_argument("--candidate", default="nometa_focal")
    parser.add_argument("--reference-source", default="diagnostics")
    parser.add_argument("--gpu-preflight-json", default=None)
    parser.add_argument("--max-background-fpr", type=float, default=0.05)
    parser.add_argument("--max-seed-gap", type=float, default=0.05)
    return parser.parse_args()


def main() -> None:
    summarize(parse_args())


if __name__ == "__main__":
    main()
