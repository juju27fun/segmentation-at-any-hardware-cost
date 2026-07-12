#!/usr/bin/env python3
"""Build the definitive paper-facing P2 decision from frozen evidence."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _candidate(report: dict[str, Any], variant: str) -> dict[str, Any]:
    row = next((item for item in report.get("candidates") or [] if item.get("variant") == variant), None)
    if row is None:
        raise ValueError(f"missing candidate {variant}")
    return row


def _diagnostic(report: dict[str, Any], variant: str) -> dict[str, Any]:
    row = next((item for item in report.get("aggregates") or [] if item.get("variant") == variant), None)
    if row is None:
        raise ValueError(f"missing diagnostics for {variant}")
    return row


def _paper_row(report: dict[str, Any], pipeline: str, variant: str, target: float = 0.10) -> dict[str, Any]:
    row = next(
        (
            item
            for item in report.get("rows") or []
            if item.get("pipeline") == pipeline
            and item.get("variant") == variant
            and abs(float(item.get("target_fpr")) - target) <= 1e-12
        ),
        None,
    )
    if row is None:
        raise ValueError(f"missing paper row {pipeline}/{variant}@{target}")
    return row


def _load_latency_samples(path: Path, selected_run_tags: set[str]) -> dict[str, Any]:
    with path.open(encoding="utf-8", newline="") as handle:
        rows = [
            row
            for row in csv.DictReader(handle)
            if row.get("pipeline") == "P2"
            and row.get("mode") == "online"
            and row.get("latency_scope") == "end_to_end"
            and row.get("run_tag") in selected_run_tags
        ]
    if not rows:
        raise ValueError(f"no selected P2 end-to-end online latency rows: {path}")

    def aggregate(column: str) -> dict[str, float | int] | None:
        values = [float(row[column]) for row in rows if row.get(column) not in (None, "")]
        if not values:
            return None
        return {
            "n": len(values),
            "median": statistics.median(values),
            "p05": _percentile(values, 0.05),
            "p95": _percentile(values, 0.95),
            "mean": statistics.fmean(values),
        }

    return {
        "status": "measured",
        "source": str(path),
        "run_tags": sorted({str(row["run_tag"]) for row in rows}),
        "device": sorted({str(row["device"]) for row in rows}),
        "samples": len(rows),
        "total_online_ms": aggregate("total_online_ms"),
        "feature_transform_ms": aggregate("feature_transform_ms"),
        "model_forward_ms": aggregate("model_forward_ms"),
        "decode_postprocess_ms": aggregate("decode_postprocess_ms"),
        "peak_gpu_allocated_mb": aggregate("peak_gpu_allocated_mb"),
        "params": sorted({int(float(row["params"])) for row in rows if row.get("params") not in (None, "")}),
    }


def _resource_summary(final_dir: Path, run_tags: set[str]) -> dict[str, Any]:
    rows = []
    for run_tag in sorted(run_tags):
        path = final_dir / "runs" / f"{run_tag}.json"
        if not path.is_file():
            continue
        run = _load(path)
        budget = run.get("param_budget_info") or {}
        checkpoint = final_dir / f"{run_tag}_best.pth"
        rows.append(
            {
                "run_tag": run_tag,
                "param_budget_target": run.get("param_budget"),
                "param_budget_scope": run.get("param_budget_scope"),
                "backbone_params": budget.get("backbone_params"),
                "full_model_params": run.get("model_size_params") or run.get("params"),
                "head_aux_params": budget.get("head_aux_params"),
                "checkpoint_bytes": checkpoint.stat().st_size if checkpoint.is_file() else None,
            }
        )
    return {
        "status": "complete" if len(rows) == len(run_tags) and rows else "incomplete",
        "runs": rows,
        "backbone_params": sorted({row["backbone_params"] for row in rows if row["backbone_params"] is not None}),
        "full_model_params": sorted({row["full_model_params"] for row in rows if row["full_model_params"] is not None}),
        "checkpoint_bytes": sorted({row["checkpoint_bytes"] for row in rows if row["checkpoint_bytes"] is not None}),
        "note": "The 500k setting is a backbone sizing target, not a full-detector parameter cap.",
    }


def _percentile(values: list[float], quantile: float) -> float:
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * quantile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def build_decision(
    final_dir: Path,
    factorial_dir: Path,
    corrected_paper_summary: Path,
    provenance_audit: Path,
    selected_latency_samples: Path | None = None,
) -> dict[str, Any]:
    selection = _load(final_dir / "final_objective_selection.json")
    diagnostics = _load(final_dir / "final_analysis" / "final_diagnostics_summary.json")
    factorial = _load(factorial_dir / "final_objective_selection.json")
    paper = _load(corrected_paper_summary)
    provenance = _load(provenance_audit)

    selected_variant = str(selection["selected_variant"])
    comparator_variant = str(selection["comparator_variant"])
    selected = _candidate(selection, selected_variant)
    comparator = _candidate(selection, comparator_variant)
    selected_diag = _diagnostic(diagnostics, selected_variant)
    comparator_diag = _diagnostic(diagnostics, comparator_variant)
    raw = _paper_row(paper, "P2", "ablation_raw")
    rich = _paper_row(paper, "P2", "ablation_raw_hilbert_stft")
    p1 = _paper_row(paper, "P1", "swin1d+yolo")
    selected_run_tags = {
        str(row["run_tag"])
        for row in diagnostics.get("rows") or []
        if row.get("variant") == selected_variant and row.get("run_tag")
    }
    selected_latency = (
        _load_latency_samples(selected_latency_samples, selected_run_tags)
        if selected_latency_samples is not None
        else {
            "status": "reference_only",
            "total_online_ms": {"median": float(raw["online_ms"])},
            "source": str(corrected_paper_summary),
        }
    )
    selected_online_ms = float(selected_latency["total_online_ms"]["median"])
    resources = _resource_summary(final_dir, selected_run_tags)

    selected_map = selected["standard"]["known_mAP@0.5"]
    selected_recall = selected["standard"]["event_recall@0.5"]
    comparator_map = comparator["standard"]["known_mAP@0.5"]
    selection_status = str(selection["status"])
    disposition = (
        "accept_final_candidate"
        if selection_status == "pass" and selected.get("eligible")
        else "bounded_reference_reject_strong_claim"
    )
    channel_delta_map = float(rich["mAP_mean"]) - float(raw["mAP_mean"])
    channel_delta_recall = float(rich["event_recall_mean"]) - float(raw["event_recall_mean"])
    channel_delta_latency = float(rich["online_ms"]) - float(raw["online_ms"])
    channel_decision = (
        "raw_preferred_by_simplicity"
        if channel_delta_map < 0.02 and channel_delta_recall < 0.03
        else "raw_hilbert_stft_material_gain"
    )
    if disposition == "accept_final_candidate":
        supported_claim = (
            "On the exact shared dual-clean annotations and at the preregistered FPR 0.10 operating point, "
            "the selected raw-input TCN+FCOS P2 pipeline provides the reported five-seed quality/latency tradeoff."
        )
    else:
        supported_claim = (
            "On the exact shared dual-clean annotations and at the preregistered FPR 0.10 operating point, "
            "the five-seed confirmation supports only a bounded P2 reference result because the frozen diagnostic "
            "gate detected class collapse; no strong positive P2 claim is retained."
        )

    return {
        "status": "final",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "evidence_inputs": {
            "final_dir": str(final_dir),
            "factorial_dir": str(factorial_dir),
            "corrected_paper_summary": str(corrected_paper_summary),
            "provenance_audit": str(provenance_audit),
            "selected_latency_samples": str(selected_latency_samples) if selected_latency_samples else None,
        },
        "primary_target_fpr": 0.10,
        "disposition": disposition,
        "selection_status": selection_status,
        "selection_reason": selection.get("selection_reason"),
        "selected_variant": selected_variant,
        "comparator_variant": comparator_variant,
        "selected": {
            "eligible": selected.get("eligible"),
            "failures": selected.get("failures") or [],
            "seeds": selection.get("expected_seeds"),
            "known_mAP@0.5": selected_map,
            "event_AP@0.5": selected["standard"]["event_AP@0.5"],
            "event_recall@0.5": selected_recall,
            "standard_background_fpr": selected["standard"]["background_fpr"],
            "stress_background_fpr_max": selected.get("stress_background_fpr_max"),
            "stress_wilson95_max": selected.get("stress_wilson95_max"),
            "diagnostics": selected_diag,
        },
        "comparator": {
            "eligible": comparator.get("eligible"),
            "failures": comparator.get("failures") or [],
            "known_mAP@0.5": comparator_map,
            "event_AP@0.5": comparator["standard"]["event_AP@0.5"],
            "event_recall@0.5": comparator["standard"]["event_recall@0.5"],
            "standard_background_fpr": comparator["standard"]["background_fpr"],
            "stress_background_fpr_max": comparator.get("stress_background_fpr_max"),
            "stress_wilson95_max": comparator.get("stress_wilson95_max"),
            "diagnostics": comparator_diag,
        },
        "objective_factorial": {
            "status": factorial.get("status"),
            "selected_variant": factorial.get("selected_variant"),
            "paired_effects": factorial.get("paired_effects") or [],
        },
        "finalist_seed_rows": [
            row
            for row in diagnostics.get("rows") or []
            if row.get("variant") in {selected_variant, comparator_variant}
        ],
        "channel_decision": {
            "decision": channel_decision,
            "raw": raw,
            "raw_hilbert_stft": rich,
            "rich_minus_raw_mAP": channel_delta_map,
            "rich_minus_raw_recall": channel_delta_recall,
            "rich_minus_raw_online_ms": channel_delta_latency,
        },
        "p1_comparison": {
            "p1": p1,
            "p2_minus_p1_mAP": float(selected_map["mean"]) - float(p1["mAP_mean"]),
            "selected_latency": selected_latency,
            "selected_online_ms": selected_online_ms,
            "raw_path_latency_reference_ms": raw.get("online_ms"),
            "p1_latency_ms": p1.get("online_ms"),
            "latency_ratio_selected_over_p1": selected_online_ms / float(p1["online_ms"]),
            "latency_scope": "exact selected five-seed objective" if selected_latency_samples else "existing corrected raw online path reference",
        },
        "resources": resources,
        "provenance": {
            "status": provenance.get("status"),
            "source_label_rows_checked": provenance.get("source_label_rows_checked"),
            "source_label_rows_matched": provenance.get("source_label_rows_matched"),
        },
        "supported_claim": supported_claim,
        "unsupported_claims": [
            "transformers outperform CNNs",
            "augmentation independently causes the P2 gain",
            "FPR 0.01 or 0.05 is robust across seeds and background populations",
            "very-long-event errors are solved",
            "P2 is embedded-deployment ready",
        ],
    }


def _fmt(value: Any) -> str:
    return "NA" if value is None else f"{float(value):.3f}"


def write_outputs(report: dict[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "final_decision.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    selected = report["selected"]
    diagnostic = selected["diagnostics"]
    lines = [
        "# P2 Final Decision",
        "",
        f"- status: `{report['status']}`",
        f"- disposition: `{report['disposition']}`",
        f"- primary target FPR: {report['primary_target_fpr']:.2f}",
        f"- selected variant: `{report['selected_variant']}`",
        f"- comparator: `{report['comparator_variant']}`",
        f"- selection reason: `{report['selection_reason']}`",
        "",
        "## Five-Seed Result",
        "",
        "| Metric | Selected |",
        "|---|---:|",
        f"| known mAP@0.5 | {_fmt(selected['known_mAP@0.5']['mean'])} +/- {_fmt(selected['known_mAP@0.5']['ci95_half'])} |",
        f"| event AP@0.5 | {_fmt(selected['event_AP@0.5']['mean'])} |",
        f"| event recall@0.5 | {_fmt(selected['event_recall@0.5']['mean'])} |",
        f"| standard FPR mean | {_fmt(selected['standard_background_fpr']['mean'])} |",
        f"| stress FPR max | {_fmt(selected['stress_background_fpr_max'])} |",
        f"| stress Wilson95 max | {_fmt(selected['stress_wilson95_max'])} |",
        f"| AP 2um | {_fmt(diagnostic['ap_2um']['mean'])} |",
        f"| AP 4um | {_fmt(diagnostic['ap_4um']['mean'])} |",
        f"| AP 10um | {_fmt(diagnostic['ap_10um']['mean'])} |",
        f"| event missed mean | {_fmt(diagnostic['event_missed']['mean'])} |",
        f"| very-long mAP@0.5 | {_fmt(diagnostic['very_long_mAP@0.5']['mean'])} |",
        "",
        "## Representation Decision",
        "",
        f"- decision: `{report['channel_decision']['decision']}`",
        f"- rich-minus-raw mAP: {_fmt(report['channel_decision']['rich_minus_raw_mAP'])}",
        f"- rich-minus-raw recall: {_fmt(report['channel_decision']['rich_minus_raw_recall'])}",
        f"- rich-minus-raw online latency: {_fmt(report['channel_decision']['rich_minus_raw_online_ms'])} ms",
        "",
        "## P1 Comparison",
        "",
        f"- selected P2 minus P1 mAP: {_fmt(report['p1_comparison']['p2_minus_p1_mAP'])}",
        f"- selected P2 online latency: {_fmt(report['p1_comparison']['selected_online_ms'])} ms",
        f"- corrected raw-path latency reference: {_fmt(report['p1_comparison']['raw_path_latency_reference_ms'])} ms",
        f"- P1 latency: {_fmt(report['p1_comparison']['p1_latency_ms'])} ms",
        f"- selected-P2/P1 latency ratio: {_fmt(report['p1_comparison']['latency_ratio_selected_over_p1'])}x",
        f"- backbone parameters: {', '.join(str(value) for value in report['resources']['backbone_params']) or 'NA'}",
        f"- full-detector parameters: {', '.join(str(value) for value in report['resources']['full_model_params']) or 'NA'}",
        f"- parameter scope: {report['resources']['note']}",
        "",
        "## Conclusion",
        "",
        report["supported_claim"],
        "",
        "This remains a pipeline comparison, not an architecture-family causal claim.",
        "",
        "## Unsupported Claims",
        "",
    ]
    lines.extend(f"- {claim}." for claim in report["unsupported_claims"])
    (output_dir / "FINAL_DECISION.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    inputs = report["evidence_inputs"]
    reproduce = [
        "# Reproduce P2 Final Summaries",
        "",
        "Run from the workspace root using the frozen artifacts. These commands perform no training.",
        "",
        "```bash",
        f"REGEN_DIR={inputs['final_dir']}/regenerated_analysis",
        "mkdir -p \"${REGEN_DIR}\"",
        "",
        ".venv/bin/python segmentation-at-any-hardware-cost/scripts/summarization/summarize_p2_finalization.py \\",
        f"  --runs-dir {inputs['final_dir']}/runs \\",
        "  --expected-seeds '7 11 42 99 123' \\",
        f"  --expected-variants {report['selected_variant']},{report['comparator_variant']} \\",
        f"  --standard-calibration {inputs['final_dir']}/calibrated_thresholds_final_standard.json \\",
        f"  --stress-calibration {inputs['final_dir']}/calibrated_thresholds_final_stress.json \\",
        f"  --diagnostics-dir {inputs['final_dir']}/diagnostics --target-fpr 0.10 \\",
        "  --output-dir \"${REGEN_DIR}/summary\"",
        "",
        ".venv/bin/python segmentation-at-any-hardware-cost/scripts/summarization/finalize_p2_study.py \\",
        f"  --final-dir {inputs['final_dir']} \\",
        f"  --factorial-dir {inputs['factorial_dir']} \\",
        f"  --corrected-paper-summary {inputs['corrected_paper_summary']} \\",
        f"  --provenance-audit {inputs['provenance_audit']} \\",
        f"  --selected-latency-samples {inputs['selected_latency_samples']} \\",
        "  --output-dir \"${REGEN_DIR}/decision\"",
        "",
        ".venv/bin/python segmentation-at-any-hardware-cost/scripts/audit/audit_p2_final_evidence.py \\",
        f"  --final-dir {inputs['final_dir']} \\",
        f"  --factorial-dir {inputs['factorial_dir']} \\",
        f"  --provenance-audit {inputs['provenance_audit']} \\",
        "  --output-dir \"${REGEN_DIR}/audit\"",
        "```",
        "",
    ]
    (output_dir / "REPRODUCE_SUMMARIES.md").write_text("\n".join(reproduce), encoding="utf-8")

    rows = []
    for label, candidate in (
        (report["selected_variant"], report["selected"]),
        (report["comparator_variant"], report["comparator"]),
    ):
        rows.append(
            {
                "variant": label,
                "known_mAP@0.5_mean": candidate["known_mAP@0.5"]["mean"],
                "known_mAP@0.5_ci95_half": candidate["known_mAP@0.5"].get("ci95_half"),
                "event_recall@0.5_mean": candidate["event_recall@0.5"]["mean"],
            }
        )
    with (output_dir / "final_candidate_table.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    _write_report_tables(report, output_dir)
    _write_report_figures(report, output_dir)


def _write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _write_report_tables(report: dict[str, Any], output_dir: Path) -> None:
    factorial_rows = []
    for effect in report["objective_factorial"]["paired_effects"]:
        for metric in ("known_mAP@0.5", "event_AP@0.5", "event_recall@0.5", "background_fpr"):
            stats = effect.get(metric) or {}
            factorial_rows.append(
                {
                    "effect": effect.get("effect"), "metric": metric, "n": stats.get("n"),
                    "mean": stats.get("mean"), "ci95_half": stats.get("ci95_half"),
                    "same_direction": stats.get("same_direction"),
                }
            )
    _write_rows(output_dir / "objective_factorial_effects.csv", factorial_rows)

    diagnostic_rows = []
    for variant, candidate in (
        (report["selected_variant"], report["selected"]),
        (report["comparator_variant"], report["comparator"]),
    ):
        diagnostic = candidate["diagnostics"]
        diagnostic_rows.append(
            {
                "variant": variant,
                "ap_2um_mean": diagnostic["ap_2um"]["mean"],
                "ap_4um_mean": diagnostic["ap_4um"]["mean"],
                "ap_10um_mean": diagnostic["ap_10um"]["mean"],
                "event_missed_mean": diagnostic["event_missed"]["mean"],
                "very_long_mAP@0.5_mean": diagnostic["very_long_mAP@0.5"]["mean"],
                "class_collapse": diagnostic.get("class_collapse"),
                "dominant_failures": ";".join(diagnostic.get("dominant_failures") or []),
            }
        )
    _write_rows(output_dir / "class_duration_failure_table.csv", diagnostic_rows)

    channel = report["channel_decision"]
    _write_rows(
        output_dir / "representation_comparison.csv",
        [
            {"representation": "raw", **channel["raw"]},
            {"representation": "raw_hilbert_stft", **channel["raw_hilbert_stft"]},
        ],
    )
    latency = report["p1_comparison"]
    _write_rows(
        output_dir / "quality_latency_table.csv",
        [
            {"pipeline": "P1_swin1d_yolo", "mAP": latency["p1"]["mAP_mean"], "online_ms": latency["p1_latency_ms"]},
            {"pipeline": f"P2_{report['selected_variant']}", "mAP": report["selected"]["known_mAP@0.5"]["mean"], "online_ms": latency["selected_online_ms"]},
        ],
    )


def _write_report_figures(report: dict[str, Any], output_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure_dir = output_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    selected = report["selected"]
    comparator = report["comparator"]
    labels = [report["selected_variant"], report["comparator_variant"]]

    fig, ax = plt.subplots(figsize=(5.4, 3.6))
    map_values = [selected["known_mAP@0.5"]["mean"], comparator["known_mAP@0.5"]["mean"]]
    map_errors = [selected["known_mAP@0.5"].get("ci95_half") or 0, comparator["known_mAP@0.5"].get("ci95_half") or 0]
    ax.errorbar(labels, map_values, yerr=map_errors, fmt="o", capsize=4, color="#176B87")
    ax.set_ylabel("Known mAP@0.5")
    ax.set_title("Five-seed aggregate uncertainty")
    fig.tight_layout()
    fig.savefig(figure_dir / "five_seed_quality_uncertainty.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.4, 3.6))
    class_labels = ["2 um", "4 um", "10 um"]
    x = range(3)
    width = 0.36
    for offset, candidate, label, color in (
        (-width / 2, selected, labels[0], "#176B87"),
        (width / 2, comparator, labels[1], "#C65D3B"),
    ):
        values = [candidate["diagnostics"][key]["mean"] for key in ("ap_2um", "ap_4um", "ap_10um")]
        ax.bar([value + offset for value in x], values, width, label=label, color=color)
    ax.set_xticks(list(x), class_labels)
    ax.set_ylabel("AP@0.5")
    ax.set_title("Per-class final diagnostics")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(figure_dir / "per_class_ap.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.4, 3.6))
    point = [selected["stress_background_fpr_max"], comparator["stress_background_fpr_max"]]
    upper = [selected["stress_wilson95_max"], comparator["stress_wilson95_max"]]
    errors = [max(0.0, float(high) - float(low)) for low, high in zip(point, upper)]
    ax.errorbar(labels, point, yerr=errors, fmt="o", capsize=4, color="#5B5F62")
    ax.axhline(0.10, color="#B33A3A", linestyle="--", linewidth=1)
    ax.set_ylabel("External-background FPR")
    ax.set_title("Worst-seed point and Wilson upper bound")
    fig.tight_layout()
    fig.savefig(figure_dir / "stress_fpr_wilson.png", dpi=180)
    plt.close(fig)

    latency = report["p1_comparison"]
    fig, ax = plt.subplots(figsize=(5.4, 3.6))
    ax.scatter([latency["p1_latency_ms"]], [latency["p1"]["mAP_mean"]], label="P1 swin1d+yolo", color="#C65D3B")
    ax.scatter([latency["selected_online_ms"]], [selected["known_mAP@0.5"]["mean"]], label=f"P2 {labels[0]}", color="#176B87")
    ax.set_xlabel("Online latency (ms)")
    ax.set_ylabel("Known mAP@0.5")
    ax.set_title("Corrected quality-latency comparison")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(figure_dir / "quality_latency.png", dpi=180)
    plt.close(fig)

    seed_rows = report.get("finalist_seed_rows") or []
    if seed_rows:
        fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.5), sharex=True)
        for variant, color in ((labels[0], "#176B87"), (labels[1], "#C65D3B")):
            rows = sorted((row for row in seed_rows if row.get("variant") == variant), key=lambda row: int(row["seed"]))
            axes[0].plot([row["seed"] for row in rows], [row["known_mAP@0.5"] for row in rows], "o-", label=variant, color=color)
            axes[1].plot([row["seed"] for row in rows], [row["event_recall@0.5"] for row in rows], "o-", label=variant, color=color)
        axes[0].set_ylabel("Known mAP@0.5")
        axes[1].set_ylabel("Event recall@0.5")
        for ax in axes:
            ax.set_xlabel("Seed")
        axes[1].legend(frameon=False)
        fig.suptitle("Finalist seed stability")
        fig.tight_layout()
        fig.savefig(figure_dir / "finalist_seed_stability.png", dpi=180)
        plt.close(fig)

    effects = report["objective_factorial"]["paired_effects"]
    if effects:
        fig, ax = plt.subplots(figsize=(7.2, 3.8))
        effect_labels = [str(effect.get("effect")) for effect in effects]
        values = [(effect.get("known_mAP@0.5") or {}).get("mean") or 0.0 for effect in effects]
        errors = [(effect.get("known_mAP@0.5") or {}).get("ci95_half") or 0.0 for effect in effects]
        ax.errorbar(effect_labels, values, yerr=errors, fmt="o", capsize=4, color="#176B87")
        ax.axhline(0.0, color="#5B5F62", linewidth=1)
        ax.set_ylabel("Paired delta known mAP@0.5")
        ax.set_title("Corrected objective factorial effects")
        ax.tick_params(axis="x", rotation=25)
        fig.tight_layout()
        fig.savefig(figure_dir / "objective_factorial_effects.png", dpi=180)
        plt.close(fig)

    channel = report["channel_decision"]
    fig, ax = plt.subplots(figsize=(5.4, 3.6))
    rep_labels = ["raw", "raw+Hilbert+STFT"]
    rep_values = [float(channel["raw"]["mAP_mean"]), float(channel["raw_hilbert_stft"]["mAP_mean"])]
    ax.bar(rep_labels, rep_values, color=["#176B87", "#C65D3B"])
    ax.set_ylabel("Known mAP@0.5")
    ax.set_title("Corrected representation comparison")
    fig.tight_layout()
    fig.savefig(figure_dir / "representation_comparison.png", dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final-dir", type=Path, required=True)
    parser.add_argument("--factorial-dir", type=Path, required=True)
    parser.add_argument("--corrected-paper-summary", type=Path, required=True)
    parser.add_argument("--provenance-audit", type=Path, required=True)
    parser.add_argument("--selected-latency-samples", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    report = build_decision(
        args.final_dir,
        args.factorial_dir,
        args.corrected_paper_summary,
        args.provenance_audit,
        args.selected_latency_samples,
    )
    output_dir = args.output_dir or args.final_dir / "final_analysis"
    write_outputs(report, output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(args.provenance_audit, output_dir / "corrected_provenance_audit.json")
    shutil.copy2(args.corrected_paper_summary, output_dir / "corrected_paper_comparison_summary.json")
    print(json.dumps({"status": "final", "selected_variant": report["selected_variant"]}, indent=2))


if __name__ == "__main__":
    main()
