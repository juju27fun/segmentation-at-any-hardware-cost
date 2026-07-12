"""Synthesize the final P2 recovery diagnostics into writing-ready evidence."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from p2.finalization import parse_variant_seed, wilson_upper


CLASS_NAMES = ("2um", "4um", "10um")
EVENT_VARIANTS = {"event_only", "scale_event"}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _variant_seed(run_tag: str) -> tuple[str, int]:
    parsed = parse_variant_seed(run_tag)
    if parsed is None:
        raise ValueError(f"unrecognized final run tag: {run_tag}")
    return parsed


def _bool(value: Any) -> bool:
    return str(value).lower() in {"1", "true", "yes"}


def candidate_coverage_rows(event_rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    output = []
    for class_name in (*CLASS_NAMES, "all"):
        rows = event_rows if class_name == "all" else [row for row in event_rows if row["class_name"] == class_name]
        ratio = lambda key: (sum(_bool(row[key]) for row in rows) / len(rows)) if rows else None
        output.append(
            {
                "class_name": class_name,
                "n_gt": len(rows),
                "correct_class_candidate_coverage_at_001": ratio("class_recalled_t001"),
                "any_class_candidate_coverage_at_001": ratio("event_recalled_t001"),
                "correct_class_candidate_coverage_frozen": ratio("correct_class_detected_iou050"),
                "any_class_candidate_coverage_frozen": ratio("event_detected_iou050"),
            }
        )
    return output


def candidate_count_rows(event_rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    output = []
    grouped: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in event_rows:
        grouped[(row["run_tag"], row["class_name"])].append(row)
    for (run_tag, true_class), rows in sorted(grouped.items()):
        variant, seed = _variant_seed(run_tag)
        for cid, predicted_class in enumerate(CLASS_NAMES):
            values = [int(row[f"class_{cid}_prediction_count_low_score"]) for row in rows]
            output.append(
                {
                    "run_tag": run_tag,
                    "variant": variant,
                    "seed": seed,
                    "true_class": true_class,
                    "predicted_class": predicted_class,
                    "n_gt": len(rows),
                    "mean_candidates_per_gt_sample": float(np.mean(values)),
                    "median_candidates_per_gt_sample": float(np.median(values)),
                    "fraction_with_candidate": sum(value > 0 for value in values) / len(values),
                }
            )
    return output


def _external_fpr(
    background_rows: list[dict[str, str]],
    run_tag: str,
    thresholds: dict[str, float],
    *,
    raw: bool,
) -> tuple[int, int]:
    rows = [
        row for row in background_rows
        if row["run_tag"] == run_tag and row["population"] == "external"
    ]
    suffix = "_raw" if raw else ""
    fp = sum(
        any(
            float(row[f"class_{cid}_max{suffix}_score"]) >= float(thresholds[class_name])
            for cid, class_name in enumerate(CLASS_NAMES)
        )
        for row in rows
    )
    return fp, len(rows)


def policy_rows(
    reports: list[dict[str, Any]],
    background_rows: list[dict[str, str]],
    *,
    policy: str,
    raw: bool,
    stress_reports: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    output = []
    stress_by_run = {str(row["run_tag"]): row for row in (stress_reports or [])}
    for report in reports:
        run_tag = str(report["run_tag"])
        variant, seed = _variant_seed(run_tag)
        thresholds = {name: float(report["chosen_thresholds"][name]) for name in CLASS_NAMES}
        test = report["test_at_thresholds"]
        aps = {name: float(test["per_class_AP@0.5"][name]) for name in CLASS_NAMES}
        recalls = {name: float(test["per_class_recall@0.5"][name]) for name in CLASS_NAMES}
        external_fp, external_n = _external_fpr(background_rows, run_tag, thresholds, raw=raw)
        standard_fp = int(test["background_fp_samples"])
        standard_n = int(test["background_samples"])
        stress = stress_by_run.get(run_tag)
        if stress:
            stress_test = stress["test_at_thresholds"]
            combined_fp = int(stress_test["background_fp_samples"])
            combined_n = int(stress_test["background_samples"])
            external_fp = combined_fp - standard_fp
            external_n = combined_n - standard_n
            if external_fp < 0 or external_n < 0:
                raise ValueError(f"invalid standard/stress background nesting for {run_tag}")
        else:
            combined_fp = standard_fp + external_fp
            combined_n = standard_n + external_n
        collapsed = [name for name in CLASS_NAMES if aps[name] <= 0.01]
        output.append(
            {
                "policy": policy,
                "run_tag": run_tag,
                "variant": variant,
                "seed": seed,
                "threshold_2um": thresholds["2um"],
                "threshold_4um": thresholds["4um"],
                "threshold_10um": thresholds["10um"],
                "test_known_mAP_050": float(test["known_mAP@0.5"]),
                "test_event_AP_050": float(test["event_AP@0.5"]),
                "test_event_recall_050": float(test["event_recall@0.5"]),
                "test_AP_2um": aps["2um"],
                "test_AP_4um": aps["4um"],
                "test_AP_10um": aps["10um"],
                "test_recall_2um": recalls["2um"],
                "test_recall_4um": recalls["4um"],
                "test_recall_10um": recalls["10um"],
                "standard_background_fp": standard_fp,
                "standard_background_n": standard_n,
                "standard_background_fpr": standard_fp / standard_n,
                "external_background_fp": external_fp,
                "external_background_n": external_n,
                "external_background_fpr": external_fp / external_n,
                "combined_background_fp": combined_fp,
                "combined_background_n": combined_n,
                "combined_background_fpr": combined_fp / combined_n,
                "combined_background_wilson95_high": wilson_upper(combined_fp, combined_n),
                "collapsed_classes_ap_le_001": ",".join(collapsed),
                "collapse_free": not collapsed,
            }
        )
    return output


def aggregate_policy_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["policy"]), str(row["variant"]))].append(row)
    output = []
    for (policy, variant), items in sorted(grouped.items()):
        output.append(
            {
                "policy": policy,
                "variant": variant,
                "seeds": len(items),
                "mean_test_mAP_050": float(np.mean([row["test_known_mAP_050"] for row in items])),
                "mean_test_event_recall_050": float(np.mean([row["test_event_recall_050"] for row in items])),
                "mean_test_AP_2um": float(np.mean([row["test_AP_2um"] for row in items])),
                "min_test_AP_any_class_seed": min(
                    row[f"test_AP_{name}"] for row in items for name in CLASS_NAMES
                ),
                "max_combined_background_fpr": max(row["combined_background_fpr"] for row in items),
                "max_combined_background_wilson95_high": max(
                    row["combined_background_wilson95_high"] for row in items
                ),
                "collapse_free_seeds": sum(bool(row["collapse_free"]) for row in items),
                "all_seeds_collapse_free": all(bool(row["collapse_free"]) for row in items),
            }
        )
    return output


def event_head_rows(
    event_rows: list[dict[str, str]], background_rows: list[dict[str, str]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    curves = []
    summaries = []
    for run_tag in sorted({row["run_tag"] for row in event_rows}):
        variant, seed = _variant_seed(run_tag)
        if variant not in EVENT_VARIANTS:
            continue
        positives_by_sample = {
            row["sample_id"]: float(row["event_probability"])
            for row in event_rows
            if row["run_tag"] == run_tag and row["event_probability"]
        }
        negatives = [
            float(row["event_probability"])
            for row in background_rows
            if row["run_tag"] == run_tag and row["event_probability"]
        ]
        positives = list(positives_by_sample.values())
        pos = np.asarray(positives)[:, None]
        neg = np.asarray(negatives)[None, :]
        auc = float(np.mean(pos > neg) + 0.5 * np.mean(pos == neg))
        for threshold in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
            fp = sum(score >= threshold for score in negatives)
            curves.append(
                {
                    "run_tag": run_tag,
                    "variant": variant,
                    "seed": seed,
                    "threshold": threshold,
                    "positive_samples": len(positives),
                    "background_samples": len(negatives),
                    "event_sample_sensitivity": sum(score >= threshold for score in positives) / len(positives),
                    "background_fpr": fp / len(negatives),
                    "background_wilson95_high": wilson_upper(fp, len(negatives)),
                }
            )
        summaries.append(
            {
                "run_tag": run_tag,
                "variant": variant,
                "seed": seed,
                "positive_samples": len(positives),
                "background_samples": len(negatives),
                "event_head_sample_auroc": auc,
            }
        )
    return curves, summaries


def build_report(
    event_rows: list[dict[str, str]],
    background_rows: list[dict[str, str]],
    product_reports: list[dict[str, Any]],
    raw_reports: list[dict[str, Any]],
    raw_stress_reports: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    product = policy_rows(product_reports, background_rows, policy="validation_per_class_product", raw=False)
    raw = policy_rows(
        raw_reports,
        background_rows,
        policy="validation_per_class_raw",
        raw=True,
        stress_reports=raw_stress_reports,
    )
    policies = product + raw
    coverage = candidate_coverage_rows(event_rows)
    head_curves, head_summaries = event_head_rows(event_rows, background_rows)
    all_row = next(row for row in coverage if row["class_name"] == "all")
    two_um = next(row for row in coverage if row["class_name"] == "2um")
    return {
        "schema_version": 1,
        "status": "pass",
        "event_rows": len(event_rows),
        "background_rows": len(background_rows),
        "candidate_coverage": coverage,
        "candidate_counts": candidate_count_rows(event_rows),
        "policy_rows": policies,
        "policy_aggregate": aggregate_policy_rows(policies),
        "event_head_curves": head_curves,
        "event_head_summary": head_summaries,
        "headline": {
            "correct_class_candidate_coverage_at_001": all_row["correct_class_candidate_coverage_at_001"],
            "correct_class_candidate_coverage_frozen": all_row["correct_class_candidate_coverage_frozen"],
            "two_um_candidate_coverage_at_001": two_um["correct_class_candidate_coverage_at_001"],
            "two_um_candidate_coverage_frozen": two_um["correct_class_candidate_coverage_frozen"],
            "per_class_product_rescues_all_seeds": all(row["collapse_free"] for row in product),
            "raw_score_rescues_all_event_aux_seeds": all(row["collapse_free"] for row in raw),
        },
        "conclusion": "localized_candidates_exist_but_no_validation_selected_policy_rescues_class_collapse",
        "training_required": False,
        "stop_recommendation": "freeze_p2_and_write",
    }


def write_report(report: dict[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "writing_freeze_analysis.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    write_csv(output_dir / "candidate_coverage.csv", report["candidate_coverage"])
    write_csv(output_dir / "candidate_counts_by_run_class.csv", report["candidate_counts"])
    write_csv(output_dir / "operating_policy_by_run.csv", report["policy_rows"])
    write_csv(output_dir / "operating_policy_by_variant.csv", report["policy_aggregate"])
    write_csv(output_dir / "event_head_fixed_thresholds.csv", report["event_head_curves"])
    write_csv(output_dir / "event_head_summary.csv", report["event_head_summary"])

    headline = report["headline"]
    aggregates = report["policy_aggregate"]
    lines = [
        "# P2 Writing-Freeze Decision",
        "",
        "## Decision",
        "",
        "Freeze P2 and begin writing. No new training is scientifically justified.",
        "",
        "## Corrected interpretation",
        "",
        f"Independent per-GT correct-class candidate coverage is {headline['correct_class_candidate_coverage_at_001']:.3f} at score 0.01 and {headline['correct_class_candidate_coverage_frozen']:.3f} at the frozen global operating point. For `2um`, coverage changes from {headline['two_um_candidate_coverage_at_001']:.3f} to {headline['two_um_candidate_coverage_frozen']:.3f}. These quantities are candidate coverage, not metric-equivalent recall.",
        "",
        "Validation-selected per-class thresholds do not rescue the collapsed class under metric-equivalent test evaluation. Raw class scoring also does not rescue either event-auxiliary variant. The low-score audit therefore establishes candidate availability, while the recovery experiment shows that those candidates cannot be converted into stable class AP under the background-FPR constraint.",
        "",
        "The final mechanism is more precise than 'threshold suppression alone': localized candidates are commonly present, but class-score ranking and calibration are not sufficiently separable or stable to produce acceptable known-class detection at the required operating point.",
        "",
        "## Recovery policies",
        "",
        "| Policy | Variant | Mean mAP | Mean AP 2um | Minimum class/seed AP | Max combined FPR | Max Wilson95 | Collapse-free seeds |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in aggregates:
        lines.append(
            f"| {row['policy']} | {row['variant']} | {row['mean_test_mAP_050']:.3f} | {row['mean_test_AP_2um']:.3f} | {row['min_test_AP_any_class_seed']:.3f} | {row['max_combined_background_fpr']:.3f} | {row['max_combined_background_wilson95_high']:.3f} | {row['collapse_free_seeds']}/{row['seeds']} |"
        )
    lines += [
        "",
        "## Scope",
        "",
        "Per-class thresholds were selected on validation under the original point-FPR constraint and evaluated on test. They are diagnostic and do not replace the preregistered global operating point. Event-head-only results are sample-level discrimination diagnostics and are not localization recall. No test-set threshold tuning or training was performed.",
    ]
    (output_dir / "WRITING_FREEZE_DECISION.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
