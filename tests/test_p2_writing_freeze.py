from __future__ import annotations

from p2.writing_freeze import candidate_coverage_rows, event_head_rows, policy_rows


def test_candidate_coverage_is_not_named_recall() -> None:
    rows = [
        {
            "class_name": "2um",
            "class_recalled_t001": "True",
            "event_recalled_t001": "True",
            "correct_class_detected_iou050": "False",
            "event_detected_iou050": "True",
        }
    ]
    result = candidate_coverage_rows(rows)
    assert result[0]["correct_class_candidate_coverage_at_001"] == 1.0
    assert result[0]["correct_class_candidate_coverage_frozen"] == 0.0
    assert not any("recall" in key for key in result[0])


def test_policy_reports_standard_background_uncertainty() -> None:
    report = {
        "run_tag": "tcn1d-fcos-p2-seed7-final_obj_plain_s7",
        "chosen_thresholds": {"2um": 0.2, "4um": 0.3, "10um": 0.4},
        "test_at_thresholds": {
            "known_mAP@0.5": 0.2,
            "event_AP@0.5": 0.3,
            "event_recall@0.5": 0.4,
            "per_class_AP@0.5": {"2um": 0.0, "4um": 0.2, "10um": 0.3},
            "per_class_recall@0.5": {"2um": 0.0, "4um": 0.4, "10um": 0.5},
            "background_fp_samples": 1,
            "background_samples": 10,
        },
    }
    row = policy_rows([report], policy="test")[0]
    assert row["standard_background_fp"] == 1
    assert row["standard_background_n"] == 10
    assert row["standard_background_fpr"] == 0.1
    assert row["standard_background_wilson95_high"] > 0.1
    assert row["collapsed_classes_ap_le_001"] == "2um"


def test_event_head_uses_all_events_and_strict_background_sensitivity() -> None:
    run_tag = "tcn1d-fcos-p2-seed7-final_obj_event_only_s7"
    rows = [
        {"run_tag": run_tag, "has_event": True, "event_probability": 0.9, "strict_content_disjoint_background": False},
        {"run_tag": run_tag, "has_event": True, "event_probability": 0.8, "strict_content_disjoint_background": False},
        {"run_tag": run_tag, "has_event": False, "event_probability": 0.2, "strict_content_disjoint_background": True},
        {"run_tag": run_tag, "has_event": False, "event_probability": 0.7, "strict_content_disjoint_background": False},
    ]
    _curves, summaries = event_head_rows(rows)
    assert summaries[0]["positive_samples"] == 2
    assert summaries[0]["background_samples"] == 2
    assert summaries[0]["strict_background_samples"] == 1
    assert summaries[0]["strict_event_head_sample_auroc"] == 1.0
