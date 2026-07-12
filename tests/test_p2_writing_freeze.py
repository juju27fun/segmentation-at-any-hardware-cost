from __future__ import annotations

from p2.writing_freeze import candidate_coverage_rows, policy_rows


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


def test_policy_combines_standard_and_external_backgrounds() -> None:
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
    backgrounds = [
        {
            "run_tag": report["run_tag"],
            "population": "external",
            "class_0_max_score": "0.25",
            "class_1_max_score": "0.0",
            "class_2_max_score": "0.0",
        },
        {
            "run_tag": report["run_tag"],
            "population": "external",
            "class_0_max_score": "0.1",
            "class_1_max_score": "0.1",
            "class_2_max_score": "0.1",
        },
    ]
    row = policy_rows([report], backgrounds, policy="test", raw=False)[0]
    assert row["combined_background_fp"] == 2
    assert row["combined_background_n"] == 12
    assert row["collapsed_classes_ap_le_001"] == "2um"


def test_policy_prefers_direct_stress_inference_for_combined_fpr() -> None:
    report = {
        "run_tag": "tcn1d-fcos-p2-seed7-final_obj_event_only_s7",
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
    stress = {
        "run_tag": report["run_tag"],
        "test_at_thresholds": {"background_fp_samples": 4, "background_samples": 15},
    }
    row = policy_rows(
        [report], [], policy="raw", raw=True, stress_reports=[stress]
    )[0]
    assert row["external_background_fp"] == 3
    assert row["external_background_n"] == 5
    assert row["combined_background_fp"] == 4
