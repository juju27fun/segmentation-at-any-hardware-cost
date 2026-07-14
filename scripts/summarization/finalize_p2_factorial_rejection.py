#!/usr/bin/env python3
"""Build the definitive P2 Gate-2 rejection from the frozen factorial."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def finalize_manifest(manifest: dict[str, Any], disposition: str) -> dict[str, Any]:
    """Mark a run complete without losing its original selection status."""
    manifest.setdefault("selection_execution_status", manifest.get("status"))
    manifest["status"] = "complete"
    manifest["study_outcome"] = disposition
    manifest["final_decision"] = "final_analysis/final_decision.json"
    return manifest


def build(factorial_dir: Path, paper_summary: Path, provenance_audit: Path) -> dict[str, Any]:
    selection = _load(factorial_dir / "final_objective_selection.json")
    diagnostics = _load(factorial_dir / "final_diagnostics_summary.json")
    paper = _load(paper_summary)
    provenance = _load(provenance_audit)
    if selection.get("status") != "fail" or selection.get("selected_variant") is not None:
        raise ValueError("factorial is not a no-eligible-candidate rejection")
    candidates = selection.get("candidates") or []
    if len(candidates) != 4 or any(candidate.get("eligible") for candidate in candidates):
        raise ValueError("expected four ineligible factorial candidates")
    raw = next(
        row
        for row in paper.get("rows") or []
        if row.get("pipeline") == "P2"
        and row.get("variant") == "ablation_raw"
        and abs(float(row.get("target_fpr")) - 0.10) <= 1e-12
    )
    rich = next(
        row
        for row in paper.get("rows") or []
        if row.get("pipeline") == "P2"
        and row.get("variant") == "ablation_raw_hilbert_stft"
        and abs(float(row.get("target_fpr")) - 0.10) <= 1e-12
    )
    return {
        "status": "final",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "disposition": "reject_no_eligible_candidate_at_gate2",
        "selection_status": "fail",
        "selection_reason": selection.get("selection_reason"),
        "primary_target_fpr": 0.10,
        "confirmation_status": "not_authorized_by_gate2",
        "candidates": candidates,
        "paired_effects": selection.get("paired_effects") or [],
        "diagnostics": diagnostics,
        "representation_reference": {
            "raw": raw,
            "raw_hilbert_stft": rich,
            "rich_minus_raw_mAP": float(rich["mAP_mean"]) - float(raw["mAP_mean"]),
            "rich_minus_raw_recall": float(rich["event_recall_mean"]) - float(raw["event_recall_mean"]),
            "rich_minus_raw_online_ms": float(rich["online_ms"]) - float(raw["online_ms"]),
        },
        "provenance": {
            "status": provenance.get("status"),
            "source_label_rows_checked": provenance.get("source_label_rows_checked"),
            "source_label_rows_matched": provenance.get("source_label_rows_matched"),
        },
        "supported_claim": (
            "On the corrected dual-clean annotations, none of the four raw-input objective variants met the "
            "predeclared internal three-seed eligibility gate: every variant exhibited known-class collapse and every "
            "variant violated at least one external-background Wilson bound at target FPR 0.10."
        ),
        "unsupported_claims": [
            "P2 provides a confirmed improvement over P1",
            "any auxiliary objective is suitable for retention",
            "the P2 candidate is stable across five seeds",
            "P2 satisfies robust external-background FPR control",
            "P2 is deployment ready",
        ],
        "evidence_inputs": {
            "factorial_dir": str(factorial_dir),
            "paper_summary": str(paper_summary),
            "provenance_audit": str(provenance_audit),
        },
    }


def write(report: dict[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "final_decision.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    lines = [
        "# P2 Final Decision: Gate-2 Rejection",
        "",
        f"- disposition: `{report['disposition']}`",
        f"- primary target FPR: {report['primary_target_fpr']:.2f}",
        "- five-seed confirmation: not authorized because no candidate passed Gate 2",
        "",
        "## Candidate Failures",
        "",
        "| Variant | Mean mAP | Mean recall | Stress FPR max | Wilson95 max | Failures |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for candidate in report["candidates"]:
        standard = candidate["standard"]
        lines.append(
            f"| {candidate['variant']} | {standard['known_mAP@0.5']['mean']:.3f} | "
            f"{standard['event_recall@0.5']['mean']:.3f} | {candidate['stress_background_fpr_max']:.3f} | "
            f"{candidate['stress_wilson95_max']:.3f} | {', '.join(candidate['failures'])} |"
        )
    lines += [
        "",
        "## Definitive Conclusion",
        "",
        report["supported_claim"],
        "",
        "No rescue search or post-hoc gate relaxation was performed.",
        "",
        "## Unsupported Claims",
        "",
        *[f"- {claim}." for claim in report["unsupported_claims"]],
    ]
    (output_dir / "FINAL_DECISION.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    with (output_dir / "factorial_candidate_failures.csv").open("w", encoding="utf-8", newline="") as handle:
        fields = ["variant", "eligible", "mAP_mean", "recall_mean", "stress_fpr_max", "wilson95_max", "failures"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for candidate in report["candidates"]:
            writer.writerow(
                {
                    "variant": candidate["variant"],
                    "eligible": candidate["eligible"],
                    "mAP_mean": candidate["standard"]["known_mAP@0.5"]["mean"],
                    "recall_mean": candidate["standard"]["event_recall@0.5"]["mean"],
                    "stress_fpr_max": candidate["stress_background_fpr_max"],
                    "wilson95_max": candidate["stress_wilson95_max"],
                    "failures": ";".join(candidate["failures"]),
                }
            )
    with (output_dir / "objective_factorial_effects.csv").open("w", encoding="utf-8", newline="") as handle:
        fields = ["effect", "metric", "mean", "ci95_half", "same_direction"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for effect in report["paired_effects"]:
            for metric in ("known_mAP@0.5", "event_AP@0.5", "event_recall@0.5", "background_fpr"):
                stats = effect[metric]
                writer.writerow(
                    {
                        "effect": effect["effect"],
                        "metric": metric,
                        "mean": stats["mean"],
                        "ci95_half": stats["ci95_half"],
                        "same_direction": stats["same_direction"],
                    }
                )
    with (output_dir / "class_collapse_table.csv").open("w", encoding="utf-8", newline="") as handle:
        fields = ["variant", "ap_2um_mean", "ap_4um_mean", "ap_10um_mean", "minimum_cell_class_ap", "collapse_cells"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in report["diagnostics"].get("aggregates") or []:
            writer.writerow(
                {
                    "variant": row["variant"],
                    "ap_2um_mean": row["ap_2um"]["mean"],
                    "ap_4um_mean": row["ap_4um"]["mean"],
                    "ap_10um_mean": row["ap_10um"]["mean"],
                    "minimum_cell_class_ap": row.get("minimum_cell_class_ap"),
                    "collapse_cells": json.dumps(row.get("class_collapse_cells") or [], sort_keys=True),
                }
            )
    _write_figures(report, output_dir / "figures")
    inputs = report["evidence_inputs"]
    reproduce = f"""# Reproduce P2 Gate-2 Rejection

Run from the workspace root. These commands perform no training.

```bash
.venv/bin/python segmentation-at-any-hardware-cost/scripts/summarization/finalize_p2_factorial_rejection.py \\
  --factorial-dir {inputs['factorial_dir']} \\
  --paper-summary {inputs['paper_summary']} \\
  --provenance-audit {inputs['provenance_audit']} \\
  --output-dir {inputs['factorial_dir']}/regenerated_rejection
```
"""
    (output_dir / "REPRODUCE_SUMMARIES.md").write_text(reproduce, encoding="utf-8")


def _write_figures(report: dict[str, Any], figure_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure_dir.mkdir(parents=True, exist_ok=True)
    candidates = report["candidates"]
    labels = [candidate["variant"] for candidate in candidates]

    fig, ax = plt.subplots(figsize=(7.0, 3.8))
    means = [candidate["standard"]["known_mAP@0.5"]["mean"] for candidate in candidates]
    errors = [candidate["standard"]["known_mAP@0.5"]["ci95_half"] for candidate in candidates]
    ax.errorbar(labels, means, yerr=errors, fmt="o", capsize=4, color="#176B87")
    ax.set_ylabel("Known mAP@0.5")
    ax.set_title("Corrected three-seed factorial uncertainty")
    fig.tight_layout()
    fig.savefig(figure_dir / "candidate_quality_uncertainty.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.0, 3.8))
    points = [candidate["stress_background_fpr_max"] for candidate in candidates]
    uppers = [candidate["stress_wilson95_max"] for candidate in candidates]
    ax.errorbar(labels, points, yerr=[max(0.0, high - point) for point, high in zip(points, uppers)], fmt="o", capsize=4, color="#5B5F62")
    ax.axhline(0.10, color="#B33A3A", linestyle="--", linewidth=1)
    ax.set_ylabel("External-background FPR")
    ax.set_title("Worst-seed point and Wilson upper bound")
    fig.tight_layout()
    fig.savefig(figure_dir / "stress_fpr_wilson_failures.png", dpi=180)
    plt.close(fig)

    aggregates = report["diagnostics"].get("aggregates") or []
    fig, ax = plt.subplots(figsize=(7.0, 3.8))
    x = list(range(len(labels)))
    width = 0.24
    for index, (metric, class_label, color) in enumerate(
        (("ap_2um", "2 um", "#176B87"), ("ap_4um", "4 um", "#5B5F62"), ("ap_10um", "10 um", "#C65D3B"))
    ):
        values = [next(row for row in aggregates if row["variant"] == variant)[metric]["mean"] for variant in labels]
        ax.bar([value + (index - 1) * width for value in x], values, width, label=class_label, color=color)
    ax.set_xticks(x, labels)
    ax.set_ylabel("AP@0.5")
    ax.set_title("Known-class collapse by objective variant")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(figure_dir / "known_class_ap_collapse.png", dpi=180)
    plt.close(fig)

    effects = report["paired_effects"]
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    effect_labels = [effect["effect"] for effect in effects]
    effect_means = [effect["known_mAP@0.5"]["mean"] for effect in effects]
    effect_errors = [effect["known_mAP@0.5"]["ci95_half"] for effect in effects]
    ax.errorbar(effect_labels, effect_means, yerr=effect_errors, fmt="o", capsize=4, color="#176B87")
    ax.axhline(0.0, color="#5B5F62", linewidth=1)
    ax.set_ylabel("Paired delta known mAP@0.5")
    ax.set_title("Objective effects do not survive seed uncertainty")
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(figure_dir / "objective_factorial_effects.png", dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--factorial-dir", type=Path, required=True)
    parser.add_argument("--paper-summary", type=Path, required=True)
    parser.add_argument("--provenance-audit", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    report = build(args.factorial_dir, args.paper_summary, args.provenance_audit)
    output_dir = args.output_dir or args.factorial_dir / "final_analysis"
    write(report, output_dir)
    shutil.copy2(args.paper_summary, output_dir / "corrected_paper_comparison_summary.json")
    shutil.copy2(args.provenance_audit, output_dir / "corrected_provenance_audit.json")
    manifest_path = args.factorial_dir / "run.json"
    manifest = _load(manifest_path)
    finalize_manifest(manifest, report["disposition"])
    manifest_path.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": "final", "disposition": report["disposition"]}, indent=2))


if __name__ == "__main__":
    main()
