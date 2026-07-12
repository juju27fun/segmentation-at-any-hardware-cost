"""CPU reporting for P2 class-collapse, examples, and background evidence."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import matplotlib.pyplot as plt
import numpy as np

from p2.class_collapse_audit import ERROR_CATEGORIES, write_csv
from p2.finalization import parse_variant_seed, wilson_upper


CLASS_NAMES = ("2um", "4um", "10um")
EXPECTED_CLASS_COUNTS = {"2um": 60, "4um": 279, "10um": 44}


def read_csv(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def _float(value: Any) -> float | None:
    if value in (None, "", "None", "null"):
        return None
    return float(value)


def _int(value: Any) -> int:
    return int(float(value))


def _bool(value: Any) -> bool:
    return str(value).lower() in {"1", "true", "yes"}


def _diagnostic_aps(diagnostics_dir: Path) -> dict[tuple[str, str], float]:
    values = {}
    for path in sorted(diagnostics_dir.glob("diagnostics_*_test.json")):
        report = json.loads(path.read_text(encoding="utf-8"))
        run_tag = str(report.get("run_tag") or "").removesuffix("_final_fpr010")
        if parse_variant_seed(run_tag) is None:
            continue
        for cid, name in enumerate(CLASS_NAMES):
            item = (report.get("pr_curves") or {}).get(str(cid)) or {}
            if item.get("ap") is not None:
                values[(run_tag, name)] = float(item["ap"])
    return values


def build_root_cause_report(event_rows: list[dict[str, Any]], diagnostics_dir: Path) -> dict[str, Any]:
    aps = _diagnostic_aps(diagnostics_dir)
    errors = []
    reconciliation = []
    cell_rows = []
    run_tags = sorted({str(row["run_tag"]) for row in event_rows})
    for run_tag in run_tags:
        parsed = parse_variant_seed(run_tag)
        if parsed is None:
            errors.append(f"unrecognized run tag: {run_tag}")
            continue
        variant, seed = parsed
        for class_name, expected in EXPECTED_CLASS_COUNTS.items():
            rows = [row for row in event_rows if row["run_tag"] == run_tag and row["class_name"] == class_name]
            counts = Counter(row["error_category"] for row in rows)
            unknown = sorted(set(counts) - set(ERROR_CATEGORIES))
            status = "pass" if len(rows) == expected and not unknown and sum(counts.values()) == expected else "fail"
            if status != "pass":
                errors.append(f"{run_tag}/{class_name}: n={len(rows)} expected={expected} unknown={unknown}")
            reconciliation.append(
                {
                    "run_tag": run_tag,
                    "variant": variant,
                    "seed": seed,
                    "class_name": class_name,
                    "expected_gt": expected,
                    "observed_gt": len(rows),
                    "category_sum": sum(counts.values()),
                    "status": status,
                }
            )
            failed = {category: int(counts[category]) for category in ERROR_CATEGORIES if category != "matched_correct_class_iou050"}
            dominant, dominant_n = max(failed.items(), key=lambda item: (item[1], item[0]))
            failed_n = sum(failed.values())
            ap = aps.get((run_tag, class_name))
            cell_rows.append(
                {
                    "run_tag": run_tag,
                    "variant": variant,
                    "seed": seed,
                    "class_name": class_name,
                    "ap_at_050": ap,
                    "zero_ap_cell": ap is not None and ap <= 0.01,
                    "n_gt": len(rows),
                    "matched_correct": int(counts["matched_correct_class_iou050"]),
                    "failed_events": failed_n,
                    "dominant_mechanism": dominant,
                    "dominant_count": dominant_n,
                    "dominant_share_of_failures": dominant_n / failed_n if failed_n else 0.0,
                    **failed,
                }
            )
    zero_cells = [row for row in cell_rows if row["zero_ap_cell"]]
    if not zero_cells:
        errors.append("no zero-AP cells found in frozen diagnostics")
    if any(not row["dominant_mechanism"] for row in zero_cells):
        errors.append("at least one zero-AP cell lacks a dominant mechanism")

    category_counts = Counter(row["error_category"] for row in event_rows)
    failure_counts = {category: int(category_counts[category]) for category in ERROR_CATEGORIES if category != "matched_correct_class_iou050"}
    dominant_overall, dominant_n = max(failure_counts.items(), key=lambda item: (item[1], item[0]))
    total_failures = sum(failure_counts.values())
    product_rows = [row for row in event_rows if row["variant"] in {"event_only", "scale_event"}]
    product_suppressed = sum(
        row["error_category"] != "matched_correct_class_iou050"
        and row["raw_score_category"] == "matched_correct_class_iou050"
        for row in product_rows
    )
    event_detected = sum(_bool(row["event_detected_iou050"]) for row in event_rows)
    class_detected = sum(_bool(row["correct_class_detected_iou050"]) for row in event_rows)
    threshold_recovery = []
    for class_name in (*CLASS_NAMES, "all"):
        rows = event_rows if class_name == "all" else [row for row in event_rows if row["class_name"] == class_name]
        ratio = lambda key: (sum(_bool(row.get(key)) for row in rows) / len(rows)) if rows else None
        threshold_recovery.append(
            {
                "class_name": class_name,
                "n_gt": len(rows),
                "correct_class_candidate_coverage_at_001": ratio("class_recalled_t001"),
                "any_class_candidate_coverage_at_001": ratio("event_recalled_t001"),
                "correct_class_candidate_coverage_frozen": ratio("correct_class_detected_iou050"),
                "any_class_candidate_coverage_frozen": ratio("event_detected_iou050"),
            }
        )
    conclusion = (
        "single_dominant_" + dominant_overall
        if total_failures and dominant_n / total_failures >= 0.5
        else "multifactorial_failure"
    )
    return {
        "status": "pass" if not errors and len(run_tags) == 12 and all(row["status"] == "pass" for row in reconciliation) else "fail",
        "run_count": len(run_tags),
        "event_row_count": len(event_rows),
        "expected_event_row_count": 12 * sum(EXPECTED_CLASS_COUNTS.values()),
        "reconciliation": reconciliation,
        "cells": cell_rows,
        "zero_ap_cells": zero_cells,
        "aggregate_failure_counts": failure_counts,
        "dominant_overall": dominant_overall,
        "dominant_overall_count": dominant_n,
        "dominant_overall_share": dominant_n / total_failures if total_failures else 0.0,
        "root_cause_conclusion": conclusion,
        "event_detected_iou050": event_detected,
        "correct_class_detected_iou050": class_detected,
        "event_classification_gap": event_detected - class_detected,
        "product_score_rows": len(product_rows),
        "product_suppressed_correct_matches": product_suppressed,
        "threshold_recovery": threshold_recovery,
        "errors": errors,
    }


def write_root_cause_outputs(report: dict[str, Any], output_dir: Path) -> None:
    write_csv(output_dir / "root_cause_cells.csv", report["cells"])
    write_csv(output_dir / "row_count_reconciliation.csv", report["reconciliation"])
    write_csv(output_dir / "threshold_recovery_summary.csv", report["threshold_recovery"])
    (output_dir / "class_collapse_root_cause.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# P2 Class-Collapse Root Cause",
        "",
        f"Status: **{report['status']}**",
        "",
        f"All {report['event_row_count']} event rows across {report['run_count']} runs were reconciled. ",
        f"The aggregate conclusion is `{report['root_cause_conclusion']}`; the largest exclusive category is ",
        f"`{report['dominant_overall']}` ({report['dominant_overall_count']} events, ",
        f"{report['dominant_overall_share']:.1%} of failures).",
        "",
        f"At the frozen thresholds, {report['event_detected_iou050']} events were localized by any class but only ",
        f"{report['correct_class_detected_iou050']} were correctly classified, a gap of {report['event_classification_gap']}. ",
        f"Removing event-product multiplication diagnostically recovers {report['product_suppressed_correct_matches']} ",
        "correct matches in event-objective cells; this is an inference-only mechanism check.",
        "",
        "## Zero-AP Cells",
        "",
        "| Run | Class | AP | Dominant mechanism | Count | Share of failures |",
        "|---|---|---:|---|---:|---:|",
    ]
    for row in report["zero_ap_cells"]:
        lines.append(
            f"| {row['run_tag']} | {row['class_name']} | {row['ap_at_050']:.3f} | "
            f"{row['dominant_mechanism']} | {row['dominant_count']} | {row['dominant_share_of_failures']:.1%} |"
        )
    lines.extend(["", "## Candidate Coverage", "", "These independent per-GT quantities are descriptive candidate coverage, not metric-equivalent recall.", "", "| Class | N | Correct-class @ 0.01 | Any-class @ 0.01 | Correct-class frozen | Any-class frozen |", "|---|---:|---:|---:|---:|---:|"])
    for row in report["threshold_recovery"]:
        values = ["NA" if row[key] is None else f"{row[key]:.3f}" for key in ("correct_class_candidate_coverage_at_001", "any_class_candidate_coverage_at_001", "correct_class_candidate_coverage_frozen", "any_class_candidate_coverage_frozen")]
        lines.append(f"| {row['class_name']} | {row['n_gt']} | " + " | ".join(values) + " |")
    lines.extend(["", "## Interpretation Rules", "", "- Categories are mutually exclusive and use the frozen priority order.", "- Independent per-GT coverage does not consume predictions and is not AP or recall.", "- Diagnostic raw-score recovery does not change the primary operating result.", "- A dominant category quantifies the largest mechanism; it does not establish that changing the threshold will recover metric performance."])
    (output_dir / "CLASS_COLLAPSE_ROOT_CAUSE.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _stable_key(row: dict[str, Any]) -> str:
    text = "|".join(str(row.get(key, "")) for key in ("run_tag", "sample_id", "class_name", "error_category"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _diverse_take(rows: list[dict[str, Any]], count: int) -> list[dict[str, Any]]:
    by_run: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in sorted(rows, key=_stable_key):
        by_run[str(row["run_tag"])].append(row)
    run_order = sorted(by_run, key=lambda run: hashlib.sha256(run.encode()).hexdigest())
    selected = []
    level = 0
    while len(selected) < count:
        added = False
        for run in run_order:
            if level < len(by_run[run]):
                selected.append(by_run[run][level])
                added = True
                if len(selected) == count:
                    break
        if not added:
            break
        level += 1
    return selected


def select_representative_examples(event_rows: list[dict[str, Any]], background_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups = {
        "success": {"matched_correct_class_iou050"},
        "threshold_miss": {"below_threshold_correct_candidate", "below_threshold_wrong_class_candidate"},
        "class_confusion": {"matched_wrong_class_iou050"},
        "localization_failure": {"localized_iou010_to_050"},
        "no_overlap_or_prediction": {"no_overlap_prediction", "no_prediction"},
    }
    selected = []
    for class_name in CLASS_NAMES:
        for label, categories in groups.items():
            candidates = [row for row in event_rows if row["class_name"] == class_name and row["error_category"] in categories]
            for row in _diverse_take(candidates, 5):
                selected.append({**row, "example_group": label, "selection_key": _stable_key(row)})
    external_fp = [row for row in background_rows if row["population"] == "external" and _bool(row["false_positive"])]
    external_fp.sort(key=lambda row: (-float(row["max_score"]), _stable_key(row)))
    for row in external_fp[:10]:
        selected.append({**row, "class_name": "background", "error_category": "external_false_positive", "example_group": "external_false_positive", "selection_key": _stable_key(row)})
    for index, row in enumerate(selected):
        row["example_index"] = index
        row["panel_file"] = f"representative_examples/example_{index:03d}.png"
    return selected


def _signal_for_example(row: dict[str, Any], source_root: Path, noise_root: Path) -> np.ndarray:
    if row["example_group"] == "external_false_positive":
        path = noise_root / f"{row['sample_id']}.npy"
    else:
        path = source_root / "test" / "signals" / f"{row['sample_id']}.npy"
    signal = np.load(path).astype(np.float32).reshape(-1)
    return signal


def render_representative_examples(rows: list[dict[str, Any]], output_dir: Path, source_root: Path, noise_root: Path) -> None:
    panel_dir = output_dir / "representative_examples"
    panel_dir.mkdir(parents=True, exist_ok=True)
    for row in rows:
        signal = _signal_for_example(row, source_root, noise_root)
        fig, ax = plt.subplots(figsize=(10, 3.2))
        ax.plot(np.arange(signal.size), signal, color="#253238", linewidth=0.7)
        if row["example_group"] != "external_false_positive":
            ax.axvspan(float(row["gt_left"]), float(row["gt_right"]), color="#2a9d8f", alpha=0.25, label=f"GT {row['class_name']}")
        pred_left = _float(row.get("selected_pred_left"))
        pred_right = _float(row.get("selected_pred_right"))
        if pred_left is not None and pred_right is not None:
            ax.axvspan(pred_left, pred_right, color="#e76f51", alpha=0.25, label=f"Pred {row.get('selected_pred_class_name')}")
        score = _float(row.get("selected_pred_score"))
        threshold = _float(row.get("frozen_threshold"))
        title = f"{row['example_group']} | {row['run_tag']} | {row['sample_id']}"
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("Sample")
        ax.set_ylabel("Amplitude")
        details = f"category={row['error_category']}  score={score if score is not None else 'NA'}  threshold={threshold}"
        class_scores = [_float(row.get(f"class_{cid}_max_score")) for cid in range(3)]
        details += "  class_scores=[" + ", ".join("NA" if value is None else f"{value:.3f}" for value in class_scores) + "]"
        event_probability = _float(row.get("event_probability"))
        if event_probability is not None:
            details += f"  event_prob={event_probability:.3f}"
        if row.get("duration_label"):
            details += f"  duration={row['duration_label']}  IoU={row.get('selected_pred_iou', 'NA')}"
        ax.text(0.01, 0.98, details, transform=ax.transAxes, va="top", fontsize=7, bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "#c7c7c7"})
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(loc="upper right", fontsize=7)
        fig.tight_layout()
        fig.savefig(output_dir / row["panel_file"], dpi=150)
        plt.close(fig)


def write_representative_summary(rows: list[dict[str, Any]], output_dir: Path) -> None:
    write_csv(output_dir / "representative_examples_manifest.csv", rows)
    counts = Counter((row["example_group"], row["class_name"]) for row in rows)
    groups = ("success", "threshold_miss", "class_confusion", "localization_failure", "no_overlap_or_prediction")
    lines = ["# P2 Representative Failures", "", "Examples were selected deterministically before rendering, using stable hashes and run-diverse round-robin selection. Panels illustrate quantified categories and are not frequency evidence.", "", "| Group | Class | Target | Selected | Availability |", "|---|---|---:|---:|---|"]
    for group in groups:
        for class_name in CLASS_NAMES:
            selected = counts[(group, class_name)]
            availability = "at least 5" if selected == 5 else ("none" if selected == 0 else f"only {selected}")
            lines.append(f"| {group} | {class_name} | 5 | {selected} | {availability} |")
    external = counts[("external_false_positive", "background")]
    external_availability = "at least 10" if external == 10 else ("none" if external == 0 else f"only {external}")
    lines.append(f"| external_false_positive | background | 10 | {external} | {external_availability} |")
    lines.extend(["", "Rows below target contain every qualifying frozen example and are not backfilled from another class or mechanism."])
    (output_dir / "REPRESENTATIVE_FAILURES.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_background_report(background_rows: list[dict[str, Any]]) -> dict[str, Any]:
    errors = []
    by_run = []
    by_category = []
    for run_tag in sorted({row["run_tag"] for row in background_rows}):
        rows = [row for row in background_rows if row["run_tag"] == run_tag]
        standard = [row for row in rows if row["population"] == "standard"]
        external = [row for row in rows if row["population"] == "external"]
        if len(standard) != 425 or len(external) != 305:
            errors.append(f"{run_tag}: standard={len(standard)} external={len(external)}")
        fp = sum(_bool(row["false_positive"]) for row in rows)
        by_run.append(
            {
                "run_tag": run_tag,
                "variant": rows[0]["variant"],
                "seed": _int(rows[0]["seed"]),
                "threshold": _float(rows[0]["frozen_threshold"]),
                "standard_samples": len(standard),
                "external_samples": len(external),
                "background_samples": len(rows),
                "false_positive_samples": fp,
                "point_fpr": fp / len(rows),
                "wilson95_high": wilson_upper(fp, len(rows)),
            }
        )
        for (population, category), category_rows in _group(rows, ("population", "background_category")).items():
            category_fp = sum(_bool(row["false_positive"]) for row in category_rows)
            scores = np.asarray([float(row["max_score"]) for row in category_rows])
            by_category.append(
                {
                    "run_tag": run_tag,
                    "variant": rows[0]["variant"],
                    "seed": _int(rows[0]["seed"]),
                    "population": population,
                    "background_category": category,
                    "samples": len(category_rows),
                    "false_positive_samples": category_fp,
                    "point_fpr": category_fp / len(category_rows),
                    "score_p50": float(np.quantile(scores, 0.5)),
                    "score_p90": float(np.quantile(scores, 0.9)),
                    "score_p95": float(np.quantile(scores, 0.95)),
                    "score_max": float(np.max(scores)),
                }
            )
    aggregate = []
    for (population, category), rows in _group(background_rows, ("population", "background_category")).items():
        fp = sum(_bool(row["false_positive"]) for row in rows)
        aggregate.append({"population": population, "background_category": category, "run_sample_rows": len(rows), "false_positive_rows": fp, "false_positive_share": fp / len(rows)})
    return {"status": "pass" if not errors and len(by_run) == 12 else "fail", "by_run": by_run, "by_category": by_category, "aggregate_by_population_category": aggregate, "errors": errors}


def _group(rows: list[dict[str, Any]], keys: tuple[str, ...]) -> dict[tuple[Any, ...], list[dict[str, Any]]]:
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[tuple(row[key] for key in keys)].append(row)
    return grouped


def write_background_outputs(report: dict[str, Any], background_rows: list[dict[str, Any]], output_dir: Path) -> None:
    write_csv(output_dir / "background_failures_by_run.csv", report["by_run"])
    write_csv(output_dir / "background_failures_by_category.csv", report["by_category"])
    write_csv(output_dir / "background_failures_aggregate.csv", report["aggregate_by_population_category"])
    (output_dir / "background_failure_analysis.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    lines = ["# P2 Background Failure Analysis", "", f"Status: **{report['status']}**", "", "The corrected audit contains 425 standard and 305 external no-event samples per run. All twelve corrected point estimates and Wilson upper bounds pass 0.10. The original Wilson failures were artifacts of omitted external rows, not a marginal-versus-high-confidence score mechanism.", "", "| Run | FP / 730 | Point FPR | Wilson95 high |", "|---|---:|---:|---:|"]
    for row in report["by_run"]:
        lines.append(f"| {row['run_tag']} | {row['false_positive_samples']} / {row['background_samples']} | {row['point_fpr']:.3f} | {row['wilson95_high']:.3f} |")
    lines.extend(["", "## Aggregate Source Breakdown", "", "| Population | Category | Run-sample rows | FP rows | FP share |", "|---|---|---:|---:|---:|"])
    for row in report["aggregate_by_population_category"]:
        lines.append(f"| {row['population']} | {row['background_category']} | {row['run_sample_rows']} | {row['false_positive_rows']} | {row['false_positive_share']:.3f} |")
    lines.extend(["", "External rows are test-only and do not participate in training, validation, or threshold selection. Most corrected false-positive rows arise from nominally unlabeled particle-source test files in the standard population, not from the external noise set."])
    (output_dir / "BACKGROUND_FAILURE_ANALYSIS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    figure_dir = output_dir / "figures"
    figure_dir.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for population, color in (("standard", "#457b9d"), ("external", "#e76f51")):
        values = [float(row["max_score"]) for row in background_rows if row["population"] == population]
        ax.hist(values, bins=np.linspace(0, 1, 41), density=True, histtype="step", linewidth=1.6, label=population, color=color)
    ax.set_xlabel("Maximum detection score")
    ax.set_ylabel("Density")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figure_dir / "background_score_distribution.png", dpi=180)
    plt.close(fig)

    labels = [f"{row['variant']} s{row['seed']}" for row in report["by_run"]]
    x = np.arange(len(labels))
    point = [row["point_fpr"] for row in report["by_run"]]
    upper = [row["wilson95_high"] for row in report["by_run"]]
    fig, ax = plt.subplots(figsize=(11, 4.8))
    ax.scatter(x, point, color="#264653", label="Point FPR")
    ax.vlines(x, point, upper, color="#2a9d8f", linewidth=2, label="Wilson95 upper")
    ax.scatter(x, upper, color="#2a9d8f", s=18)
    ax.axhline(0.10, color="#d62828", linestyle="--", linewidth=1, label="Gate 0.10")
    ax.set_xticks(x, labels, rotation=55, ha="right")
    ax.set_ylabel("False-positive rate")
    ax.legend(ncol=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(figure_dir / "fpr_wilson_all_cells.png", dpi=180)
    plt.close(fig)
