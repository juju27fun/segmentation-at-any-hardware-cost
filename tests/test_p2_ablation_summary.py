import csv
import json
from pathlib import Path

from scripts.audit.inspect_p2_long_event_handling import inspect
from scripts.summarization.summarize_p2_augmentation_calibration import summarize as summarize_augmentation_calibration
from scripts.summarization.summarize_p2_augmentation_screening import summarize as summarize_augmentation_screening
from scripts.summarization.summarize_p2_augmentation_screening import _run_parts
from scripts.summarization.summarize_p2_class_disambiguation_tuning import summarize as summarize_class_disambiguation
from scripts.summarization.summarize_p2_class_disambiguation_tuning import _weight_label
from scripts.summarization.summarize_p2_event_gate_tuning import select_stage_a_modes
from scripts.summarization.summarize_p2_evidence_gate import _dominant_blocker
from scripts.summarization.summarize_p2_hard_c1_ablation import infer_component_diagnosis, summarize


def test_ablation_diagnosis_flags_multimodal_underperformance():
    raw = {"known_mAP@0.5_mean": 0.42, "event_recall@0.5_mean": 0.60}
    full_plain = {"known_mAP@0.5_mean": 0.30, "seed_gap_known_mAP@0.5": 0.04}
    event_aux = {"known_mAP@0.5_mean": 0.22, "event_recall@0.5_mean": 0.35}
    scale_ord = {"known_mAP@0.5_mean": 0.28, "seed_gap_known_mAP@0.5": 0.20}
    balanced = {"known_mAP@0.5_mean": 0.50}

    report = infer_component_diagnosis(
        raw=raw,
        full_plain=full_plain,
        event_aux=event_aux,
        scale_ord=scale_ord,
        class_balanced=balanced,
    )

    assert "multimodal_feature_stack_underperforms_raw" in report["labels"]
    assert "event_aux_collapses_recall" in report["labels"]
    assert "scale_ordinal_seed_instability" in report["labels"]
    assert "class_balancing_promising" in report["labels"]


def test_ablation_summary_aggregates_seed_gap():
    rows = [
        {"ablation": "raw", "seed": 42, "known_mAP@0.5": 0.40, "event_recall@0.5": 0.60},
        {"ablation": "raw", "seed": 123, "known_mAP@0.5": 0.50, "event_recall@0.5": 0.70},
        {"ablation": "full_plain", "seed": 42, "known_mAP@0.5": 0.20, "event_recall@0.5": 0.30},
    ]

    report = summarize(rows)

    raw = [row for row in report["by_ablation"] if row["ablation"] == "raw"][0]
    assert raw["known_mAP@0.5_mean"] == 0.45
    assert raw["seed_gap_known_mAP@0.5"] == 0.09999999999999998


def test_evidence_blocker_prioritizes_hard_c1_over_tiny_sanity_miss():
    blocker = _dominant_blocker(
        sanity_full_map=0.848,
        hard_full_42_fpr=0.03,
        delta=-0.20,
        seed_gap=0.20,
        hard_full_42_recall=0.30,
        diagnostic=None,
    )

    assert blocker["label"] == "missed_events"


def _write_cache(root: Path):
    (root / "train" / "labels").mkdir(parents=True)
    (root / "train" / "features").mkdir(parents=True)
    with (root / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["split", "label_path", "feature_path", "source_kind"])
        writer.writeheader()
        writer.writerow(
            {
                "split": "train",
                "label_path": "train/labels/a.txt",
                "feature_path": "train/features/a.npy",
                "source_kind": "particle",
            }
        )
    (root / "train" / "labels" / "a.txt").write_text(
        "0 0.5 0.10\n1 0.5 0.20\n2 0.5 0.40\n",
        encoding="utf-8",
    )


def test_long_event_inspection_reports_level_eligibility(tmp_path):
    root = tmp_path / "cache"
    _write_cache(root)

    report = inspect(root, input_length=1000, strides=[10, 20, 40], range_multipliers=[2, 4])

    rows = report["by_split_class"]["train"]
    assert rows["2um"]["width_p50"] == 100.0
    assert rows["4um"]["width_p50"] == 200.0
    assert rows["10um"]["width_p50"] == 400.0
    # The narrowest overlapping interval wins at shared locations; the audit
    # must expose the resulting displacement rather than only zero-positive GTs.
    wide_event = next(
        row
        for row in report["assignment_events"]
        if row["class_name"] == "10um"
    )
    assert wide_event["overlap_displaced_positive_points"] > 0
    assert 0.0 <= wide_event["assignment_retention"] < 1.0
    assert 0.0 <= wide_event["assigned_center_quality_mean"] <= 1.0
    assert json.loads(json.dumps(report))


def test_long_event_inspection_can_filter_splits(tmp_path):
    root = tmp_path / "cache"
    _write_cache(root)

    report = inspect(
        root,
        input_length=1000,
        strides=[10, 20, 40],
        range_multipliers=[2, 4],
        splits={"train"},
    )

    assert report["splits"] == ["train"]
    assert report["events"] == 3


def test_event_gate_selection_prefers_accepted_stage_a_within_map_band():
    baseline = {
        "known_mAP@0.5_mean": 0.35,
        "event_recall@0.5_mean": 0.48,
        "known_cls_errors_mean": 100.0,
        "very_long_mAP@0.5_mean": 0.03,
    }
    aggregate = [
        {
            "stage": "stageA",
            "candidate": "product",
            "event_aux_score_mode": "product",
            "event_aux_gate_threshold": 0.5,
            "accepted": False,
            "known_mAP@0.5_mean": 0.40,
            "event_recall@0.5_mean": 0.60,
            "known_cls_errors_mean": 250.0,
            "rejection_reasons": ["class_errors_above_1p5x_full_plain"],
        },
        {
            "stage": "stageA",
            "candidate": "sqrt_product",
            "event_aux_score_mode": "sqrt_product",
            "event_aux_gate_threshold": 0.5,
            "accepted": True,
            "known_mAP@0.5_mean": 0.39,
            "event_recall@0.5_mean": 0.58,
            "known_cls_errors_mean": 130.0,
            "rejection_reasons": [],
        },
    ]

    selected = select_stage_a_modes(aggregate, baseline)

    assert [row["candidate"] for row in selected] == ["sqrt_product"]


def test_class_disambiguation_summary_flags_class_error_reduction():
    rows = [
        {
            "stage": "stageB",
            "candidate": "w005_class_none",
            "seed": 42,
            "known_mAP@0.5": 0.41,
            "event_recall@0.5": 0.63,
            "background_fpr": 0.03,
            "known_cls_errors": 190,
            "very_long_mAP@0.5": 0.045,
        },
        {
            "stage": "stageB",
            "candidate": "w005_class_none",
            "seed": 123,
            "known_mAP@0.5": 0.45,
            "event_recall@0.5": 0.65,
            "background_fpr": 0.04,
            "known_cls_errors": 200,
            "very_long_mAP@0.5": 0.050,
        },
    ]
    baselines = {
        "full_plain": {"known_cls_errors_mean": 102.0},
        "w010_product": {"known_cls_errors_mean": 274.0},
    }

    report = summarize_class_disambiguation(rows, baselines)
    candidate = report["by_candidate"][0]

    assert candidate["promoted"] is True
    assert candidate["full_acceptance"] is False


def test_class_disambiguation_summary_rejects_any_seed_fpr_regression():
    rows = [
        {
            "stage": "stageB",
            "candidate": "w005_class_none",
            "seed": 42,
            "known_mAP@0.5": 0.45,
            "event_recall@0.5": 0.66,
            "background_fpr": 0.04,
            "known_cls_errors": 180,
            "very_long_mAP@0.5": 0.045,
        },
        {
            "stage": "stageB",
            "candidate": "w005_class_none",
            "seed": 123,
            "known_mAP@0.5": 0.46,
            "event_recall@0.5": 0.67,
            "background_fpr": 0.06,
            "known_cls_errors": 180,
            "very_long_mAP@0.5": 0.050,
        },
    ]
    baselines = {
        "full_plain": {"known_cls_errors_mean": 102.0},
        "w010_product": {"known_cls_errors_mean": 274.0},
    }

    report = summarize_class_disambiguation(rows, baselines)
    candidate = report["by_candidate"][0]

    assert candidate["background_fpr_max"] == 0.06
    assert candidate["promoted"] is False
    assert "any_seed_fpr_above_005" in candidate["rejection_reasons"]


def test_class_disambiguation_confirmation_can_warn_on_class_errors():
    rows = [
        {
            "stage": "stageB",
            "candidate": "w005_class_none",
            "seed": 42,
            "known_mAP@0.5": 0.43,
            "event_recall@0.5": 0.65,
            "background_fpr": 0.04,
            "known_cls_errors": 310,
            "very_long_mAP@0.5": 0.045,
        },
        {
            "stage": "stageB",
            "candidate": "w005_class_none",
            "seed": 123,
            "known_mAP@0.5": 0.45,
            "event_recall@0.5": 0.66,
            "background_fpr": 0.04,
            "known_cls_errors": 320,
            "very_long_mAP@0.5": 0.050,
        },
    ]
    baselines = {
        "full_plain": {"known_cls_errors_mean": 102.0},
        "w010_product": {"known_cls_errors_mean": 274.0},
    }

    strict = summarize_class_disambiguation(rows, baselines)["by_candidate"][0]
    relaxed = summarize_class_disambiguation(
        rows,
        baselines,
        class_error_policy="preferred",
    )["by_candidate"][0]

    assert strict["promoted"] is False
    assert "class_errors_not_reduced_25pct_vs_w010" in strict["rejection_reasons"]
    assert relaxed["promoted"] is True
    assert "class_errors_not_reduced_25pct_vs_w010" in relaxed["warnings"]


def test_class_stability_run_tags_keep_candidate_label():
    assert _weight_label("tcn1d-fcos-p2-seed7-classstable_cw_auto025_s7") == "cw_auto025"
    assert _weight_label("tcn1d-fcos-p2-seed42-classstable_cw_2um200_s42") == "cw_2um200"


def test_augmentation_screening_promotes_only_balanced_gain():
    rows = [
        {
            "candidate": "baseline",
            "seed": 42,
            "known_mAP@0.5": 0.40,
            "event_recall@0.5": 0.50,
            "background_fpr": 0.30,
            "diagnostic_available": True,
        },
        {
            "candidate": "baseline",
            "seed": 123,
            "known_mAP@0.5": 0.50,
            "event_recall@0.5": 0.60,
            "background_fpr": 0.35,
            "diagnostic_available": True,
        },
        {
            "candidate": "gain_noise",
            "seed": 42,
            "known_mAP@0.5": 0.55,
            "event_recall@0.5": 0.65,
            "background_fpr": 0.25,
            "diagnostic_available": True,
        },
        {
            "candidate": "gain_noise",
            "seed": 123,
            "known_mAP@0.5": 0.57,
            "event_recall@0.5": 0.66,
            "background_fpr": 0.28,
            "diagnostic_available": True,
        },
        {
            "candidate": "fpr_bad",
            "seed": 42,
            "known_mAP@0.5": 0.60,
            "event_recall@0.5": 0.70,
            "background_fpr": 0.50,
            "diagnostic_available": True,
        },
    ]

    report = summarize_augmentation_screening(rows)
    promoted = [row["candidate"] for row in report["promoted_candidates"]]
    rejected = {row["candidate"]: row["rejection_reasons"] for row in report["by_candidate"]}

    assert promoted == ["gain_noise"]
    assert "fpr_regression" in rejected["fpr_bad"]


def test_run_parts_groups_jupyter_seed_epoch_tags():
    candidate, seed = _run_parts("tcn1d-fcos-p2-seed42-jupyter_range_m32_48_s42_e3")

    assert candidate == "range_m32_48"
    assert seed == 42


def test_augmentation_calibration_promotes_only_fixed_fpr_gain():
    rows = [
        {
            "target_fpr": 0.05,
            "candidate": "baseline",
            "seed": 42,
            "known_mAP@0.5": 0.45,
            "event_recall@0.5": 0.60,
            "background_fpr": 0.04,
            "event_missed": 40,
            "very_long_mAP@0.5": 0.10,
            "diagnostic_available": True,
            "selection_status": "fpr_constrained",
        },
        {
            "target_fpr": 0.05,
            "candidate": "baseline",
            "seed": 123,
            "known_mAP@0.5": 0.47,
            "event_recall@0.5": 0.62,
            "background_fpr": 0.05,
            "event_missed": 38,
            "very_long_mAP@0.5": 0.11,
            "diagnostic_available": True,
            "selection_status": "fpr_constrained",
        },
        {
            "target_fpr": 0.05,
            "candidate": "gain_frequency_low",
            "seed": 42,
            "known_mAP@0.5": 0.50,
            "event_recall@0.5": 0.66,
            "background_fpr": 0.04,
            "event_missed": 30,
            "very_long_mAP@0.5": 0.14,
            "diagnostic_available": True,
            "selection_status": "fpr_constrained",
        },
        {
            "target_fpr": 0.05,
            "candidate": "gain_frequency_low",
            "seed": 123,
            "known_mAP@0.5": 0.51,
            "event_recall@0.5": 0.67,
            "background_fpr": 0.05,
            "event_missed": 29,
            "very_long_mAP@0.5": 0.13,
            "diagnostic_available": True,
            "selection_status": "fpr_constrained",
        },
        {
            "target_fpr": 0.05,
            "candidate": "gain_composition_strong",
            "seed": 42,
            "known_mAP@0.5": 0.55,
            "event_recall@0.5": 0.70,
            "background_fpr": 0.12,
            "event_missed": 20,
            "very_long_mAP@0.5": 0.18,
            "diagnostic_available": True,
            "selection_status": "fpr_constrained",
        },
        {
            "target_fpr": 0.05,
            "candidate": "missed_bad",
            "seed": 42,
            "known_mAP@0.5": 0.55,
            "event_recall@0.5": 0.70,
            "background_fpr": 0.04,
            "event_missed": 40,
            "very_long_mAP@0.5": 0.18,
            "diagnostic_available": True,
            "selection_status": "fpr_constrained",
        },
    ]

    report = summarize_augmentation_calibration(rows)
    promoted = [row["candidate"] for row in report["promoted_candidates"]]
    rejected = {
        row["candidate"]: row["rejection_reasons"]
        for target in report["by_target"]
        for row in target["by_candidate"]
    }

    assert promoted == ["gain_frequency_low"]
    grouped = {
        row["candidate"]: row
        for target in report["by_target"]
        for row in target["by_candidate"]
    }
    assert grouped["gain_frequency_low"]["seeds"] == [42, 123]
    assert "test_fpr_above_target" in rejected["gain_composition_strong"]
    assert "no_missed_event_gain" in rejected["missed_bad"]
