"""Generate corrected paper-facing P2 tables, figures, and prose."""

from __future__ import annotations

import csv
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from p2.class_collapse_reporting import CLASS_NAMES, read_csv
from p2.class_collapse_audit import ERROR_CATEGORIES, write_csv


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _fmt(value: Any) -> str:
    return "NA" if value is None else f"{float(value):.3f}"


def _candidate_rows(selection: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for candidate in selection["candidates"]:
        rows.append(
            {
                "variant": candidate["variant"],
                "eligible": candidate["eligible"],
                "mean_mAP@0.5": candidate["standard"]["known_mAP@0.5"]["mean"],
                "mAP_ci95_half": candidate["standard"]["known_mAP@0.5"]["ci95_half"],
                "mean_event_recall@0.5": candidate["standard"]["event_recall@0.5"]["mean"],
                "stress_fpr_max": candidate["stress_background_fpr_max"],
                "stress_wilson95_max": candidate["stress_wilson95_max"],
                "failures": ";".join(candidate["failures"]),
            }
        )
    return rows


def build_paper_tables(
    *,
    audit_dir: Path,
    factorial_dir: Path,
    gate_a_dir: Path,
    paper_summary_path: Path,
    writing_freeze_path: Path | None = None,
) -> dict[str, Any]:
    table_dir = audit_dir / "paper" / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)
    selection = _load(gate_a_dir / "corrected_selection/final_objective_selection.json")
    identity = _load(gate_a_dir / "gate_a_audit/class_identity_audit.json")
    root_cause = _load(audit_dir / "class_collapse/class_collapse_root_cause.json")
    background = _load(audit_dir / "background_failure_analysis.json")
    paper_summary = _load(paper_summary_path)
    writing_freeze = _load(writing_freeze_path) if writing_freeze_path else None

    dataset_rows = []
    for split, counts in identity["data_identity"]["source_counts"].items():
        dataset_rows.append(
            {
                "split": split,
                "files": counts["files"],
                "2um_events": counts["2um"],
                "4um_events": counts["4um"],
                "10um_events": counts["10um"],
                "unclear_events": counts["unclear"],
                "unclear_policy": "localization/event target; masked known-class loss",
            }
        )
    write_csv(table_dir / "01_dataset_label_policy.csv", dataset_rows)

    config_rows = []
    for run_path in sorted((factorial_dir / "runs").glob("*.json")):
        run = _load(run_path)
        variant = next(
            row["variant"] for row in root_cause["cells"] if row["run_tag"] == run["run_tag"]
        )
        config_rows.append(
            {
                "run_tag": run["run_tag"],
                "variant": variant,
                "seed": run["seed"],
                "epochs": run["epochs"],
                "channels": ",".join(run["channels"]),
                "lambda_scale_ord": run["lambda_scale_ord"],
                "event_aux_weight": run["event_aux_weight"],
                "event_aux_score_mode": run["event_aux_score_mode"],
                "backbone_params": run["param_budget_info"]["backbone_params"],
                "full_model_params": run["param_budget_info"]["full_model_params"],
            }
        )
    write_csv(table_dir / "02_factorial_configuration.csv", config_rows)
    candidate_rows = _candidate_rows(selection)
    write_csv(table_dir / "03_candidate_quality_fpr_uncertainty.csv", candidate_rows)

    effect_rows = []
    for effect in selection["paired_effects"]:
        for metric in ("known_mAP@0.5", "event_AP@0.5", "event_recall@0.5", "background_fpr"):
            stats = effect[metric]
            effect_rows.append(
                {
                    "effect": effect["effect"],
                    "metric": metric,
                    "mean": stats["mean"],
                    "ci95_half": stats["ci95_half"],
                    "same_direction": stats["same_direction"],
                }
            )
    write_csv(table_dir / "04_objective_factorial_effects.csv", effect_rows)
    write_csv(table_dir / "05_per_class_ap_collapse.csv", root_cause["cells"])
    event_vs_class = read_csv(audit_dir / "class_collapse/event_vs_class_detection.csv")
    write_csv(table_dir / "06_event_vs_known_class_detection.csv", event_vs_class)
    decomposition = read_csv(audit_dir / "class_collapse/collapse_summary_by_run.csv")
    write_csv(table_dir / "07_error_decomposition_by_run.csv", decomposition)
    write_csv(table_dir / "08_standard_external_background.csv", background["by_run"])

    representation_rows = [
        row for row in paper_summary["rows"]
        if row["pipeline"] == "P2" and float(row["target_fpr"]) == 0.10
        and row["variant"] in {"ablation_raw", "ablation_raw_hilbert_stft"}
    ]
    write_csv(table_dir / "09_representation_quality_latency.csv", representation_rows)
    chronology = [
        {"stage": "augmentation", "question": "Can train-only perturbations improve robust detection?", "outcome": "No stable fixed-FPR gain; sensitivity gains often increased false positives.", "evidence": "P2_AUGMENTATION_NEGATIVE_RESULTS.md"},
        {"stage": "DCR", "question": "Can proposal refinement repair class confusion?", "outcome": "Rejected by candidate gates.", "evidence": "P2_FINALIZATION_EXECUTION_LOG.md"},
        {"stage": "class_disambiguation", "question": "Can auxiliary class supervision stabilize minority classes?", "outcome": "No conclusive stable gain.", "evidence": "EXPERIMENT_LOG.md"},
        {"stage": "FCOS assignment", "question": "Are long events outside assignment ranges?", "outcome": "Assignment coverage was not the primary bottleneck.", "evidence": "P2_FCOS_LONG_EVENT_ASSIGNMENT_AUDIT.md"},
        {"stage": "long-event recovery", "question": "Can decode or long-box changes recover missed events?", "outcome": "No large decode/NMS unlock.", "evidence": "P2_FINALIZATION_EXECUTION_LOG.md"},
        {"stage": "final objectives", "question": "Do scale/event objectives improve the corrected raw detector?", "outcome": "All effect intervals span zero; all variants exhibit class collapse.", "evidence": "p2_final_objective_factorial_e10"},
        {"stage": "Gate-A correction", "question": "Were external backgrounds actually evaluated?", "outcome": "Original rows were omitted; corrected evaluation passes FPR/Wilson for all cells.", "evidence": "P2_GATE_A_CORRECTNESS_AUDIT.md"},
    ]
    write_csv(table_dir / "10_rejected_hypothesis_chronology.csv", chronology)
    if writing_freeze:
        write_csv(table_dir / "11_operating_policy_recovery.csv", writing_freeze["policy_aggregate"])
        write_csv(table_dir / "12_event_head_discrimination.csv", writing_freeze["event_head_summary"])
    return {
        "selection": selection,
        "root_cause": root_cause,
        "background": background,
        "candidate_rows": candidate_rows,
        "representation_rows": representation_rows,
        "effect_rows": effect_rows,
        "event_vs_class": event_vs_class,
        "writing_freeze": writing_freeze,
    }


def write_paper_figures(report: dict[str, Any], audit_dir: Path) -> None:
    figure_dir = audit_dir / "paper" / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    candidates = report["candidate_rows"]
    labels = [row["variant"] for row in candidates]
    colors = ["#264653", "#2a9d8f", "#e9c46a", "#e76f51"]

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(labels, [row["mean_mAP@0.5"] for row in candidates], yerr=[row["mAP_ci95_half"] for row in candidates], capsize=4, color=colors)
    ax.set_ylabel("Known mAP@0.5")
    ax.set_title("Three-seed candidate quality and uncertainty")
    fig.tight_layout()
    fig.savefig(figure_dir / "candidate_map_uncertainty.png", dpi=180)
    plt.close(fig)

    cells = report["root_cause"]["cells"]
    means = {variant: [] for variant in labels}
    for variant in labels:
        for class_name in CLASS_NAMES:
            values = [row["ap_at_050"] for row in cells if row["variant"] == variant and row["class_name"] == class_name]
            means[variant].append(float(np.mean(values)))
    x = np.arange(3)
    width = 0.18
    fig, ax = plt.subplots(figsize=(8, 4.3))
    for index, variant in enumerate(labels):
        ax.bar(x + (index - 1.5) * width, means[variant], width, label=variant, color=colors[index])
    ax.set_xticks(x, CLASS_NAMES)
    ax.set_ylabel("Mean AP@0.5")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figure_dir / "known_class_ap_by_variant.png", dpi=180)
    plt.close(fig)

    map_effects = [row for row in report["effect_rows"] if row["metric"] == "known_mAP@0.5"]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.errorbar([row["effect"] for row in map_effects], [row["mean"] for row in map_effects], yerr=[row["ci95_half"] for row in map_effects], fmt="o", capsize=4, color="#264653")
    ax.axhline(0, color="#888888", linewidth=1)
    ax.set_ylabel("Paired delta mAP@0.5")
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(figure_dir / "objective_effects.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    for row, color in zip(candidates, colors):
        ax.scatter(row["mean_event_recall@0.5"], row["mean_mAP@0.5"], label=row["variant"], color=color, s=55)
    ax.set_xlabel("Mean event recall@0.5")
    ax.set_ylabel("Mean known mAP@0.5")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figure_dir / "event_recall_vs_known_map.png", dpi=180)
    plt.close(fig)

    event_rows = read_csv(audit_dir / "class_collapse/collapse_event_rows.csv")
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
    for ax, class_name in zip(axes, CLASS_NAMES):
        rows = [row for row in event_rows if row["class_name"] == class_name]
        counts = Counter(row["error_category"] for row in rows)
        values = [counts[category] for category in ERROR_CATEGORIES]
        ax.barh(range(len(ERROR_CATEGORIES)), values, color="#457b9d")
        ax.set_title(class_name)
        ax.set_yticks(range(len(ERROR_CATEGORIES)), [category.replace("_", " ") for category in ERROR_CATEGORIES], fontsize=7)
    fig.tight_layout()
    fig.savefig(figure_dir / "error_mechanism_by_class.png", dpi=180)
    plt.close(fig)

    correct = [float(row["max_correct_class_score"]) for row in event_rows]
    competing = [float(row["max_incorrect_class_score"]) for row in event_rows]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    bins = np.linspace(0, 1, 41)
    ax.hist(correct, bins=bins, histtype="step", density=True, label="Correct class", color="#2a9d8f")
    ax.hist(competing, bins=bins, histtype="step", density=True, label="Competing class", color="#e76f51")
    ax.set_xlabel("Maximum IoU-matched candidate score")
    ax.set_ylabel("Density")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figure_dir / "correct_vs_competing_scores.png", dpi=180)
    plt.close(fig)

    representation = report["representation_rows"]
    fig, ax = plt.subplots(figsize=(5.8, 4.3))
    for row in representation:
        ax.scatter(row["online_ms"], row["mAP_mean"], s=70, label=row["variant"])
    ax.set_xlabel("Online latency (ms)")
    ax.set_ylabel("Mean mAP@0.5")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figure_dir / "representation_quality_latency.png", dpi=180)
    plt.close(fig)

    for source, target in (
        (audit_dir / "figures/fpr_wilson_all_cells.png", figure_dir / "fpr_wilson_all_cells.png"),
        (audit_dir / "figures/background_score_distribution.png", figure_dir / "background_score_distribution.png"),
    ):
        shutil.copy2(source, target)

    manifest = read_csv(audit_dir / "representative_examples_manifest.csv")
    wanted = ("success", "threshold_miss", "class_confusion", "localization_failure", "no_overlap_or_prediction", "external_false_positive")
    chosen = [next((row for row in manifest if row["example_group"] == group), None) for group in wanted]
    chosen = [row for row in chosen if row is not None]
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.5))
    for ax, row in zip(axes.flat, chosen):
        image = plt.imread(audit_dir / row["panel_file"])
        ax.imshow(image)
        ax.set_title(row["example_group"].replace("_", " "), fontsize=9)
        ax.axis("off")
    for ax in axes.flat[len(chosen):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(figure_dir / "representative_failure_montage.png", dpi=180)
    plt.close(fig)


def write_manuscript(report: dict[str, Any], audit_dir: Path) -> None:
    manuscript = audit_dir / "paper" / "manuscript"
    manuscript.mkdir(parents=True, exist_ok=True)
    candidates = {row["variant"]: row for row in report["candidate_rows"]}
    root = report["root_cause"]
    methods = """# P2 Methods Draft

The P2 study used the registered corrected dual-clean dataset containing 2,888 signal files split into 1,848 training, 462 validation, and 578 test files. Labels followed a four-source-class policy (`2um`, `4um`, `10um`, and `unclear`). The first three classes were detector classification targets. `unclear` intervals contributed localization and event-presence supervision but were mapped to class ID -1 with zero classification weight. A post-study identity audit matched all 2,888 unaugmented cache labels to their registered source labels and traced ten events per source class through the loaded target representation.

Signals were represented by the normalized raw channel for the final factorial. The canonical feature cache was produced with train-only gain/composition augmentation; validation and test rows were not augmented. The detector combined a parameter-scaled TCN backbone with a one-dimensional feature pyramid and FCOS head. The approximately 500,000-parameter constraint applied to the backbone; the complete detector contained approximately 2.77 million trainable parameters including the feature pyramid, detection head, and optional auxiliary head.

The final experiment was a 2x2 factorial crossing scale-ordinal supervision and event-presence supervision. Four variants (`plain`, `scale_only`, `event_only`, and `scale_event`) were trained for ten epochs with seeds 7, 42, and 123 under otherwise fixed settings. Score thresholds were selected on validation data only by the global background-FPR 0.10 rule. Standard evaluation used the canonical test split. Corrected external-background evaluation appended 305 registered test-only noise signals, producing 730 no-event samples per run; these external rows were absent from training, validation, and threshold selection.

Eligibility required point FPR and Wilson 95% upper bound at or below 0.10 for every seed, no known-class AP collapse to 0.01 or below, complete protocol evidence, and stable quality. Objective effects were computed as paired seed-wise factorial contrasts with 95% t-intervals. Gate 2 stopped the study when no candidate satisfied all conditions. The subsequent root-cause audit used frozen checkpoints and fixed thresholds only. A final diagnostic recovery experiment selected one threshold per class on validation under the same global point-FPR constraint and evaluated metric-equivalent AP, precision, recall, and background FPR on test. Event-objective checkpoints were also reevaluated using raw class scores without event-score multiplication. These post-hoc policies test mechanism and do not replace the preregistered global operating point.
"""
    (manuscript / "METHODS.md").write_text(methods, encoding="utf-8")

    threshold_all = next(row for row in root["threshold_recovery"] if row["class_name"] == "all")
    threshold_2um = next(row for row in root["threshold_recovery"] if row["class_name"] == "2um")
    zero_cell_count = len(root["zero_ap_cells"])
    recovery = report.get("writing_freeze") or {}
    recovery_rows = recovery.get("policy_aggregate") or []
    product_ap2 = max(
        (row["mean_test_AP_2um"] for row in recovery_rows if row["policy"] == "validation_per_class_product"),
        default=float("nan"),
    )
    raw_ap2 = max(
        (row["mean_test_AP_2um"] for row in recovery_rows if row["policy"] == "validation_per_class_raw"),
        default=float("nan"),
    )
    results = f"""# P2 Results Draft

All twelve factorial cells, checkpoint audits, and corrected background evaluations completed. No candidate was eligible. `plain` had the highest mean known-class mAP ({candidates['plain']['mean_mAP@0.5']:.3f}) but a wide three-seed 95% half-width ({candidates['plain']['mAP_ci95_half']:.3f}) and known-class collapse. Event supervision increased mean event recall from {candidates['plain']['mean_event_recall@0.5']:.3f} for `plain` to {candidates['event_only']['mean_event_recall@0.5']:.3f} for `event_only`, but did not produce stable known-class quality. Every paired objective-effect confidence interval spanned zero.

Every variant contained at least one seed/class AP cell at or below 0.01. In contrast to the original frozen report, all corrected external-background evaluations passed: candidate-level maximum point FPR ranged from 0.047 to 0.059 and maximum Wilson upper bounds ranged from 0.064 to 0.078. The original stress files had recorded the manifest without loading its 305 rows; the corrected evaluation is authoritative.

The event-level audit reconciled {root['event_row_count']} known-class rows. Independent per-GT correct-class candidate coverage was {threshold_all['correct_class_candidate_coverage_at_001']:.3f} overall and {threshold_2um['correct_class_candidate_coverage_at_001']:.3f} for `2um` at score 0.01; at the frozen operating thresholds these values fell to {threshold_all['correct_class_candidate_coverage_frozen']:.3f} and {threshold_2um['correct_class_candidate_coverage_frozen']:.3f}. These descriptive quantities do not consume predictions and are not metric-equivalent recall. The largest exclusive category was `below_threshold_correct_candidate` ({root['dominant_overall_count']} events; {root['dominant_overall_share']:.1%} of failures), showing that localized low-score candidates are usually available.

Validation-selected per-class product thresholds nevertheless failed to rescue any seed: the best variant-level mean `2um` AP was {product_ap2:.3f}, and every variant retained a seed/class AP at or below 0.01. Removing event-score multiplication also failed, with best mean `2um` AP {raw_ap2:.3f} across the event-objective variants. Thus low-score candidate availability is not sufficient for usable detection; class-score ranking and calibration do not remain separable and stable under the background-FPR constraint.

At frozen thresholds, {root['event_detected_iou050']} events had an IoU>=0.5 prediction of any class whereas {root['correct_class_detected_iou050']} had a correct-class match, leaving an event-versus-classification gap of {root['event_classification_gap']}. Disabling event-product multiplication recovered {root['product_suppressed_correct_matches']} correct matches diagnostically in event-objective cells, indicating that product scoring exacerbated suppression but could not explain collapse in variants without event scoring.

Five-seed confirmation was not authorized because no corrected candidate passed Gate 2. In the earlier representation comparison, raw+Hilbert+STFT improved mean mAP by approximately 0.004 and recall by approximately 0.013 at an online latency cost of approximately 2.0 ms; this did not justify the added representation complexity.
"""
    (manuscript / "RESULTS.md").write_text(results, encoding="utf-8")

    discussion = """# P2 Discussion Draft

P2 retained useful class-agnostic event sensitivity, but event detection did not translate into reliable particle-size classification. The event-level decomposition shows whether a signal was detected and whether its physical class was recovered as separate questions; aggregate recall alone therefore overstates task completion. The root-cause evidence is interpreted as a property of this representation, supervision, detector, and finite dataset rather than proof that a broader architecture family cannot solve the problem.

Global FPR control materially changes apparent rankings because raising one shared threshold suppresses low-scoring minority-class detections. However, the validation-selected per-class recovery test demonstrates that suppression is not a sufficient causal explanation: the abundant low-score candidates do not yield stable AP when false positives and one-to-one metric matching are enforced. Corrected external-background results show that robust FPR was not the final failing gate; class-score separability, known-class collapse, and seed instability were. Wide three-seed intervals and effect intervals spanning zero prevent crediting either auxiliary objective with a reliable improvement.

The representation ablation provides similarly bounded evidence. Hilbert/STFT features did not offer enough corrected quality gain to offset their online cost, but this does not establish that spectral information is generally unhelpful. The preregistered negative result is scientifically useful because it rules out several plausible, inexpensive modifications under a controlled protocol and exposes the distinction between event sensitivity and class separability.

Future work on class-aware calibration, richer class supervision, additional minority-class data, or a new architecture would constitute a new preregistered study. It should not be appended as rescue tuning to the closed P2 experiment.
"""
    (manuscript / "DISCUSSION.md").write_text(discussion, encoding="utf-8")

    limitations = """# P2 Limitations Draft

Only three factorial seeds were authorized before Gate 2, so uncertainty intervals remain wide. Five-seed confirmation was skipped by rule rather than compute scarcity because no candidate was eligible. The global validation-selected threshold couples background control to minority-class recall and may disadvantage classes with systematically lower scores.

P2 and P1 are not architecture-controlled, preventing a causal CNN-versus-transformer interpretation. The external-background set contains 305 signals from known recorded noise conditions and cannot represent every deployment environment. The original external-background evaluation silently omitted these rows; all stress claims in the original frozen decision are superseded by the Gate-A correction.

Fixed lower thresholds, validation-selected per-class thresholds, raw class scoring, and event-head-only analyses are post-hoc diagnostics. They explain potential mechanisms but are not corrected primary results. Independent per-GT candidate coverage can assign one prediction to more than one overlapping ground-truth interval and must not be interpreted as AP or recall. Representative panels were selected deterministically and illustrate quantified categories; they do not establish category frequencies. SNR-stratified claims are omitted where reliable event-level SNR metadata is unavailable.
"""
    (manuscript / "LIMITATIONS.md").write_text(limitations, encoding="utf-8")


def write_root_cause_decision(report: dict[str, Any], audit_dir: Path) -> None:
    root = report["root_cause"]
    recovery_text = (
        "The final validation-selected per-class and raw-score recovery experiment did not rescue any seed, so threshold suppression is descriptive of candidate removal but is not a sufficient intervention. "
        if report.get("writing_freeze") else ""
    )
    text = f"""# P2 Root-Cause Decision

## Decision

The original Gate-2 disposition remains `reject_no_eligible_candidate_at_gate2`, but its external-background rationale is corrected. All variants pass corrected point-FPR and Wilson gates. Every variant remains ineligible because known-class AP collapses in at least one seed/class cell.

The frozen event-level audit concludes `{root['root_cause_conclusion']}` at the level of independent per-GT categories. Its largest exclusive mechanism is `{root['dominant_overall']}` ({root['dominant_overall_count']} events, {root['dominant_overall_share']:.1%} of failures), and it dominates all {len(root['zero_ap_cells'])} zero-AP cells. Candidate coverage falls sharply between score 0.01 and the frozen global operating thresholds, especially for `2um`. {recovery_text}The definitive interpretation is that localized candidates are commonly available, but class-score ranking and calibration are not sufficiently separable or stable to produce known-class AP under the required FPR control. Product scoring exacerbates suppression in event-objective variants but is not the shared cause.

## Scientific Interpretation

Gate A excluded source/cache class mapping, ambiguous-target masking, checkpoint reconstruction, and evaluator class order as explanations. It also repaired the external-background omission. Workstream B quantifies the remaining model-output mechanisms without changing thresholds or checkpoints. Diagnostic score-mode changes are not promoted.

## Stop Decision

No P2 candidate is retained, no five-seed confirmation is authorized, and no further training or rescue search belongs to this study. P2 is closed after this supplementary audit and manuscript handoff. Any class-aware calibration, new representation, new model, or additional-data experiment requires a separately preregistered study.
"""
    (audit_dir / "ROOT_CAUSE_DECISION.md").write_text(text, encoding="utf-8")
