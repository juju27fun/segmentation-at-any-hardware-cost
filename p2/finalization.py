"""Protocol auditing and predeclared internal selection for the final P2 study."""

from __future__ import annotations

import json
import math
import re
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable


VARIANTS = ("plain", "scale_only", "event_only", "scale_event")
COMPLEXITY = {name: index for index, name in enumerate(VARIANTS)}
METRICS = ("known_mAP@0.5", "event_AP@0.5", "event_recall@0.5", "background_fpr")

_RUN_PATTERNS = (
    (re.compile(r"(?:final_obj|abl_c1_raw)_plain_s(?P<seed>\d+)$"), "plain"),
    (re.compile(r"(?:final_obj_scale_only|abl_c1_raw_scale_ord)_s(?P<seed>\d+)$"), "scale_only"),
    (re.compile(r"(?:final_obj_event_only|abl_c1_raw_event_aux)_s(?P<seed>\d+)$"), "event_only"),
    (re.compile(r"(?:final_obj_scale_event_s|abl_c1_raw_s)(?P<seed>\d+)$"), "scale_event"),
)

_EXPECTED_OBJECTIVES = {
    "plain": {"lambda_scale_ord": 0.0, "event_aux_weight": 0.0, "event_aux_score_mode": "none"},
    "scale_only": {"lambda_scale_ord": 0.1, "event_aux_weight": 0.0, "event_aux_score_mode": "none"},
    "event_only": {"lambda_scale_ord": 0.0, "event_aux_weight": 0.5, "event_aux_score_mode": "product"},
    "scale_event": {"lambda_scale_ord": 0.1, "event_aux_weight": 0.5, "event_aux_score_mode": "product"},
}
_EXPECTED_CACHE_SUFFIX = (
    "datasets/interim/segmentation-at-any-hardware-cost/"
    "p2_c1_multimodal_dual_clean_jupyter_gain_composition_strong_v1"
)


def parse_variant_seed(run_tag: str) -> tuple[str, int] | None:
    """Return the factorial cell represented by a final or retained run tag."""
    for pattern, variant in _RUN_PATTERNS:
        match = pattern.search(run_tag)
        if match:
            return variant, int(match.group("seed"))
    return None


def _close(left: Any, right: float, tolerance: float = 1e-9) -> bool:
    try:
        return math.isclose(float(left), right, rel_tol=0.0, abs_tol=tolerance)
    except (TypeError, ValueError):
        return False


def audit_run_protocol(run: dict[str, Any], variant: str, seed: int) -> list[str]:
    """Check fields that must match before a checkpoint can enter the matrix."""
    errors: list[str] = []
    if run.get("seed") != seed:
        errors.append("seed_mismatch")
    if run.get("channels") != ["signal"]:
        errors.append("channels_not_raw_signal")
    if int(run.get("epochs") or -1) != 10:
        errors.append("epochs_not_10")
    if not _close(run.get("background_sample_weight"), 2.0):
        errors.append("background_sample_weight_not_2")
    if str(run.get("fcos_range_multipliers")) != "32,48":
        errors.append("fcos_ranges_not_32_48")
    if int(run.get("param_budget") or -1) != 500_000:
        errors.append("param_budget_not_500000")
    if not str(run.get("dataset") or "").endswith(_EXPECTED_CACHE_SUFFIX):
        errors.append("dataset_not_canonical_corrected_cache")

    expected = _EXPECTED_OBJECTIVES[variant]
    for key, value in expected.items():
        actual = run.get(key)
        if isinstance(value, float):
            if not _close(actual, value):
                errors.append(f"{key}_mismatch")
        elif actual != value:
            errors.append(f"{key}_mismatch")

    if variant in {"scale_only", "scale_event"}:
        if not _close(run.get("scale_ord_margin"), 0.5):
            errors.append("scale_ord_margin_not_0p5")
        weights = [float(value) for value in (run.get("scale_ord_class_weights") or [])]
        if weights != [1.0, 1.0, 2.0]:
            errors.append("scale_ord_class_weights_not_1_1_2")

    provenance = run.get("dataset_provenance") or {}
    source = str(provenance.get("source_dataset") or "")
    if "dual_clean_candidate" not in source and "dual-clean" not in source:
        errors.append("source_not_corrected_dual_clean")
    augmentation = run.get("dataset_augmentation") or {}
    if augmentation.get("enabled") is not True or augmentation.get("train_only") is not True:
        errors.append("corrected_train_only_augmentation_not_enabled")
    if int(provenance.get("augmentation_variants_per_sample") or -1) != 1:
        errors.append("augmentation_variants_per_sample_not_1")
    if int(provenance.get("augmentation_seed") or -1) != 42:
        errors.append("augmentation_seed_not_42")
    history = run.get("history") or []
    if len(history) != 10:
        errors.append("history_not_10_epochs")
    numeric_evidence = {
        key: run.get(key)
        for key in (
            "best_val_mAP@0.5",
            "test_loss",
            "test_mAP@0.3",
            "test_mAP@0.5",
            "test_mAP@0.7",
            "test_event_AP@0.5",
            "test_background_fp_rate",
            "total_training_time_sec",
        )
    }
    for epoch_index, row in enumerate(history):
        for key, value in row.items():
            if key != "epoch" and isinstance(value, (int, float)):
                numeric_evidence[f"history[{epoch_index}].{key}"] = value
    non_finite = sorted(
        key
        for key, value in numeric_evidence.items()
        if not isinstance(value, (int, float)) or not math.isfinite(float(value))
    )
    if non_finite:
        errors.append(f"non_finite_numeric_evidence:{non_finite}")
    return errors


def audit_runs(
    runs_dir: Path,
    expected_seeds: Iterable[int],
    expected_variants: Iterable[str] = VARIANTS,
    allow_missing: bool = False,
) -> dict[str, Any]:
    """Audit matrix completeness, uniqueness, and protocol compatibility."""
    seeds = tuple(sorted(set(int(seed) for seed in expected_seeds)))
    variants = tuple(expected_variants)
    cells: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    ignored: list[str] = []
    for path in sorted(runs_dir.glob("*.json")):
        run = json.loads(path.read_text(encoding="utf-8"))
        parsed = parse_variant_seed(str(run.get("run_tag") or path.stem))
        if parsed is None:
            ignored.append(path.name)
            continue
        variant, seed = parsed
        if variant not in variants or seed not in seeds:
            ignored.append(path.name)
            continue
        cells[(variant, seed)].append({"path": str(path), "run": run})

    rows: list[dict[str, Any]] = []
    errors: list[str] = []
    for variant in variants:
        for seed in seeds:
            matches = cells.get((variant, seed), [])
            if not matches:
                if not allow_missing:
                    errors.append(f"missing:{variant}:seed{seed}")
                rows.append({"variant": variant, "seed": seed, "status": "missing", "path": None, "errors": []})
                continue
            if len(matches) > 1:
                errors.append(f"duplicate:{variant}:seed{seed}")
                rows.append(
                    {
                        "variant": variant,
                        "seed": seed,
                        "status": "duplicate",
                        "path": [match["path"] for match in matches],
                        "errors": ["duplicate_cell"],
                    }
                )
                continue
            match = matches[0]
            protocol_errors = audit_run_protocol(match["run"], variant, seed)
            if protocol_errors:
                errors.extend(f"{variant}:seed{seed}:{error}" for error in protocol_errors)
            rows.append(
                {
                    "variant": variant,
                    "seed": seed,
                    "status": "pass" if not protocol_errors else "fail",
                    "path": match["path"],
                    "run_tag": match["run"].get("run_tag"),
                    "errors": protocol_errors,
                }
            )

    complete = all(row["status"] == "pass" for row in rows)
    return {
        "status": "pass" if complete else ("partial" if allow_missing and not errors else "fail"),
        "runs_dir": str(runs_dir),
        "expected_seeds": list(seeds),
        "expected_variants": list(variants),
        "cells": rows,
        "ignored_files": ignored,
        "errors": errors,
    }


def wilson_upper(successes: int, total: int, z: float = 1.959963984540054) -> float | None:
    """Upper Wilson score bound for a binomial proportion."""
    if total <= 0:
        return None
    p = successes / total
    z2 = z * z
    denominator = 1.0 + z2 / total
    center = p + z2 / (2.0 * total)
    spread = z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)
    return (center + spread) / denominator


def load_calibration_rows(path: Path, target_fpr: float) -> list[dict[str, Any]]:
    """Normalize calibration reports for the selected operating point."""
    reports = json.loads(path.read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    for report in reports:
        if not _close(report.get("max_background_fpr"), target_fpr):
            continue
        parsed = parse_variant_seed(str(report.get("run_tag") or ""))
        if parsed is None:
            continue
        variant, seed = parsed
        test = report.get("test_at_threshold") or {}
        fp = int(test.get("background_fp_samples") or 0)
        total = int(test.get("background_samples") or 0)
        rows.append(
            {
                "run_tag": report.get("run_tag"),
                "variant": variant,
                "seed": seed,
                "target_fpr": target_fpr,
                "selection_status": report.get("selection_status"),
                "chosen_threshold": report.get("chosen_threshold"),
                **{metric: test.get(metric) for metric in METRICS},
                "background_samples": total,
                "background_fp_samples": fp,
                "background_fpr_wilson95_high": wilson_upper(fp, total),
            }
        )
    return sorted(rows, key=lambda row: (str(row["variant"]), int(row["seed"])))


def _stats(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {
            "n": 0,
            "mean": None,
            "std": None,
            "min": None,
            "max": None,
            "gap": None,
            "ci95_half": None,
        }
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    t95 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776}.get(len(values), 1.96 if len(values) > 5 else None)
    return {
        "n": len(values),
        "mean": statistics.fmean(values),
        "std": std,
        "min": min(values),
        "max": max(values),
        "gap": max(values) - min(values),
        "ci95_half": t95 * std / math.sqrt(len(values)) if t95 is not None else None,
    }


def _group(rows: list[dict[str, Any]]) -> dict[str, dict[int, dict[str, Any]]]:
    grouped: dict[str, dict[int, dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        grouped[str(row["variant"])][int(row["seed"])] = row
    return grouped


def _factorial_effects(
    standard: dict[str, dict[int, dict[str, Any]]],
    seeds: tuple[int, ...],
) -> list[dict[str, Any]]:
    effect_pairs = {
        "scale_without_event": ("scale_only", "plain"),
        "event_without_scale": ("event_only", "plain"),
        "scale_with_event": ("scale_event", "event_only"),
        "event_with_scale": ("scale_event", "scale_only"),
    }
    if not all(seed in standard.get(variant, {}) for variant in VARIANTS for seed in seeds):
        return []
    rows: list[dict[str, Any]] = []
    for effect, (positive, negative) in effect_pairs.items():
        item: dict[str, Any] = {"effect": effect}
        for metric in METRICS:
            values = [
                float(standard[positive][seed][metric]) - float(standard[negative][seed][metric])
                for seed in seeds
            ]
            item[metric] = _stats(values)
            item[metric]["same_direction"] = all(value >= 0.0 for value in values) or all(
                value <= 0.0 for value in values
            )
            item[metric]["per_seed"] = {str(seed): value for seed, value in zip(seeds, values)}
        rows.append(item)
    interaction: dict[str, Any] = {"effect": "interaction"}
    for metric in METRICS:
        values = [
            float(standard["scale_event"][seed][metric])
            - float(standard["scale_only"][seed][metric])
            - float(standard["event_only"][seed][metric])
            + float(standard["plain"][seed][metric])
            for seed in seeds
        ]
        interaction[metric] = _stats(values)
        interaction[metric]["same_direction"] = all(value >= 0.0 for value in values) or all(
            value <= 0.0 for value in values
        )
        interaction[metric]["per_seed"] = {str(seed): value for seed, value in zip(seeds, values)}
    rows.append(interaction)
    return rows


def select_finalists(
    standard_rows: list[dict[str, Any]],
    stress_rows: list[dict[str, Any]],
    expected_seeds: Iterable[int],
    target_fpr: float = 0.10,
    map_equivalence: float = 0.02,
    recall_equivalence: float = 0.03,
    diagnostics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Apply the frozen FPR, quality, stability, and simplicity rules."""
    seeds = tuple(sorted(set(int(seed) for seed in expected_seeds)))
    standard = _group(standard_rows)
    stress = _group(stress_rows)
    diagnostic_by_variant = {
        str(row.get("variant")): row for row in (diagnostics or {}).get("aggregates") or []
    }
    observed_variants = set(standard) | set(stress) | set(diagnostic_by_variant)
    variants = tuple(variant for variant in VARIANTS if variant in observed_variants)
    candidates: list[dict[str, Any]] = []
    for variant in variants:
        standard_by_seed = standard.get(variant, {})
        stress_by_seed = stress.get(variant, {})
        failures: list[str] = []
        missing_standard = sorted(set(seeds) - set(standard_by_seed))
        missing_stress = sorted(set(seeds) - set(stress_by_seed))
        if missing_standard:
            failures.append(f"missing_standard_seeds:{missing_standard}")
        if missing_stress:
            failures.append(f"missing_stress_seeds:{missing_stress}")
        if diagnostics is not None:
            diagnostic = diagnostic_by_variant.get(variant)
            if diagnostic is None or sorted(diagnostic.get("seeds") or []) != list(seeds):
                failures.append("incomplete_diagnostics")
            elif diagnostic.get("class_collapse"):
                failures.append("class_collapse")
        for seed in seeds:
            standard_row = standard_by_seed.get(seed)
            row = stress_by_seed.get(seed)
            if standard_row is None or row is None:
                continue
            if standard_row.get("selection_status") != "fpr_constrained":
                failures.append(f"standard_not_fpr_constrained_seed{seed}")
            if row.get("selection_status") != "fpr_constrained":
                failures.append(f"stress_not_fpr_constrained_seed{seed}")
            if not _close(standard_row.get("chosen_threshold"), float(row.get("chosen_threshold") or -1.0)):
                failures.append(f"standard_stress_threshold_mismatch_seed{seed}")
            fpr = row.get("background_fpr")
            upper = row.get("background_fpr_wilson95_high")
            if fpr is None or float(fpr) > target_fpr:
                failures.append(f"stress_point_fpr_seed{seed}")
            if upper is None or float(upper) > target_fpr:
                failures.append(f"stress_wilson95_seed{seed}")
        metric_stats = {}
        for metric in METRICS:
            values = [
                float(standard_by_seed[seed][metric])
                for seed in seeds
                if seed in standard_by_seed and standard_by_seed[seed].get(metric) is not None
            ]
            metric_stats[metric] = _stats(values)
        candidates.append(
            {
                "variant": variant,
                "complexity_rank": COMPLEXITY[variant],
                "eligible": not failures,
                "failures": failures,
                "standard": metric_stats,
                "stress_background_fpr_max": max(
                    (float(row["background_fpr"]) for row in stress_by_seed.values() if row.get("background_fpr") is not None),
                    default=None,
                ),
                "stress_wilson95_max": max(
                    (
                        float(row["background_fpr_wilson95_high"])
                        for row in stress_by_seed.values()
                        if row.get("background_fpr_wilson95_high") is not None
                    ),
                    default=None,
                ),
            }
        )

    eligible = [candidate for candidate in candidates if candidate["eligible"]]
    eligible = [candidate for candidate in eligible if candidate["standard"]["known_mAP@0.5"]["mean"] is not None]
    eligible.sort(
        key=lambda candidate: (
            float(candidate["standard"]["known_mAP@0.5"]["mean"]),
            float(candidate["standard"]["event_recall@0.5"]["mean"] or -1.0),
            -int(candidate["complexity_rank"]),
        ),
        reverse=True,
    )
    selected = None
    reason = "no_eligible_candidate"
    selection_status = "fail"
    if eligible:
        top = eligible[0]
        top_map = float(top["standard"]["known_mAP@0.5"]["mean"])
        top_recall = float(top["standard"]["event_recall@0.5"]["mean"])
        equivalent = [
            candidate
            for candidate in eligible
            if top_map - float(candidate["standard"]["known_mAP@0.5"]["mean"]) < map_equivalence
            and top_recall - float(candidate["standard"]["event_recall@0.5"]["mean"]) < recall_equivalence
        ]
        selected = min(equivalent, key=lambda candidate: int(candidate["complexity_rank"]))
        reason = "simplest_within_equivalence_margin" if selected is not top else "highest_eligible_quality"
        selection_status = "pass"

    bounded = [
        candidate
        for candidate in candidates
        if set(candidate["failures"]) == {"class_collapse"}
        and candidate["standard"]["known_mAP@0.5"]["mean"] is not None
    ]
    if selected is None and bounded:
        selected = min(
            bounded,
            key=lambda candidate: (
                int(candidate["complexity_rank"]),
                float(candidate["standard"]["known_mAP@0.5"]["gap"] or 0.0),
            ),
        )
        reason = "no_fully_eligible_candidate_simplest_bounded_fallback"
        selection_status = "bounded"

    comparator = None
    if selected is not None:
        comparison_pool = eligible if selection_status == "pass" else bounded
        if selected["variant"] != "plain":
            plain = next((candidate for candidate in comparison_pool if candidate["variant"] == "plain"), None)
            comparator = plain or next((candidate for candidate in comparison_pool if candidate is not selected), None)
        else:
            alternatives = [candidate for candidate in comparison_pool if candidate is not selected]
            alternatives.sort(
                key=lambda candidate: float(candidate["standard"]["known_mAP@0.5"]["mean"]),
                reverse=True,
            )
            comparator = alternatives[0] if alternatives else None

    return {
        "status": selection_status,
        "target_fpr": target_fpr,
        "expected_seeds": list(seeds),
        "map_equivalence_margin": map_equivalence,
        "recall_equivalence_margin": recall_equivalence,
        "diagnostics_gate_applied": diagnostics is not None,
        "candidates": candidates,
        "paired_effects": _factorial_effects(standard, seeds) if set(variants) == set(VARIANTS) else [],
        "selected_variant": selected["variant"] if selected else None,
        "comparator_variant": comparator["variant"] if comparator else None,
        "selection_reason": reason,
        "claim_disposition": "candidate_eligible" if selection_status == "pass" else "bounded_rejection_or_limitation",
    }


def summarize_final_diagnostics(
    diagnostics_dir: Path,
    expected_variants: Iterable[str],
    expected_seeds: Iterable[int],
    artifact_suffix: str = "_final_fpr010",
) -> dict[str, Any]:
    """Aggregate paper-facing failure diagnostics for frozen finalists."""
    variants = tuple(expected_variants)
    seeds = tuple(sorted(set(int(seed) for seed in expected_seeds)))
    rows: list[dict[str, Any]] = []
    for path in sorted(diagnostics_dir.glob("diagnostics_*_test.json")):
        report = json.loads(path.read_text(encoding="utf-8"))
        run_tag = str(report.get("run_tag") or "")
        base_tag = run_tag[: -len(artifact_suffix)] if artifact_suffix and run_tag.endswith(artifact_suffix) else run_tag
        parsed = parse_variant_seed(base_tag)
        if parsed is None:
            continue
        variant, seed = parsed
        if variant not in variants or seed not in seeds:
            continue
        duration_rows = ((report.get("scale_metrics") or {}).get("by_duration") or {}).get("bins") or []
        very_long = next((row for row in duration_rows if row.get("label") == "very_long"), {})
        tide = (report.get("tide") or {}).get("counts") or {}
        event_tide = (report.get("event_tide") or {}).get("counts") or {}
        pr_curves = report.get("pr_curves") or {}
        threshold_metrics = report.get("threshold_metrics") or {}
        rows.append(
            {
                "variant": variant,
                "seed": seed,
                "run_tag": base_tag,
                "threshold": report.get("threshold"),
                "known_mAP@0.5": threshold_metrics.get("known_mAP@0.5"),
                "event_AP@0.5": threshold_metrics.get("event_AP@0.5"),
                "event_recall@0.5": threshold_metrics.get("event_recall@0.5"),
                "background_fpr": threshold_metrics.get("background_fpr"),
                "ap_2um": (pr_curves.get("0") or {}).get("ap"),
                "ap_4um": (pr_curves.get("1") or {}).get("ap"),
                "ap_10um": (pr_curves.get("2") or {}).get("ap"),
                "known_cls_errors": tide.get("cls"),
                "known_loc_errors": tide.get("loc"),
                "known_missed": tide.get("missed"),
                "event_missed": event_tide.get("missed"),
                "very_long_mAP@0.5": very_long.get("mAP@0.5"),
                "dominant_failure": (report.get("dominant_failure") or {}).get("label"),
                "source": str(path),
            }
        )

    by_cell = {(str(row["variant"]), int(row["seed"])): row for row in rows}
    missing = [
        {"variant": variant, "seed": seed}
        for variant in variants
        for seed in seeds
        if (variant, seed) not in by_cell
    ]
    metric_names = (
        "known_mAP@0.5",
        "event_AP@0.5",
        "event_recall@0.5",
        "background_fpr",
        "ap_2um",
        "ap_4um",
        "ap_10um",
        "known_cls_errors",
        "known_loc_errors",
        "known_missed",
        "event_missed",
        "very_long_mAP@0.5",
    )
    aggregates = []
    for variant in variants:
        variant_rows = [row for row in rows if row["variant"] == variant]
        item: dict[str, Any] = {
            "variant": variant,
            "seeds": sorted(int(row["seed"]) for row in variant_rows),
            "dominant_failures": sorted(
                {str(row["dominant_failure"]) for row in variant_rows if row.get("dominant_failure")}
            ),
        }
        for metric in metric_names:
            item[metric] = _stats(
                [float(row[metric]) for row in variant_rows if row.get(metric) is not None]
            )
        collapse_cells = [
            {"seed": int(row["seed"]), "class": metric.removeprefix("ap_"), "ap": float(row[metric])}
            for row in variant_rows
            for metric in ("ap_2um", "ap_4um", "ap_10um")
            if row.get(metric) is not None and float(row[metric]) <= 0.01
        ]
        item["class_collapse"] = bool(collapse_cells)
        item["class_collapse_cells"] = collapse_cells
        item["minimum_cell_class_ap"] = min(
            (
                float(row[metric])
                for row in variant_rows
                for metric in ("ap_2um", "ap_4um", "ap_10um")
                if row.get(metric) is not None
            ),
            default=None,
        )
        item["minimum_mean_class_ap"] = min(
            (
                float(item[metric]["mean"])
                for metric in ("ap_2um", "ap_4um", "ap_10um")
                if item[metric]["mean"] is not None
            ),
            default=None,
        )
        aggregates.append(item)
    return {
        "status": "pass" if rows and not missing else "fail",
        "expected_variants": list(variants),
        "expected_seeds": list(seeds),
        "rows": rows,
        "aggregates": aggregates,
        "missing_cells": missing,
    }


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
