import json
from pathlib import Path

from scripts.summarization.summarize_p2_detector_hardbg_gate import summarize


def _write_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def test_detector_hardbg_gate_requires_standard_and_stress_fpr(tmp_path):
    _write_json(
        tmp_path / "augmentation_calibration_summary.json",
        {
            "by_target": [
                {
                    "target_fpr": 0.05,
                    "by_candidate": [
                        {
                            "candidate": "bg50_ref_global",
                            "promoted": True,
                            "diagnostics_complete": True,
                            "seeds": [7, 42, 99],
                            "background_fpr_max": 0.04,
                        }
                    ],
                }
            ]
        },
    )
    _write_json(
        tmp_path / "calibrated_thresholds_detector_hardbg_stress_fpr005.json",
        [
            {
                "run_tag": f"tcn1d-fcos-p2-seed{seed}-jupyter_bg20_ref_s{seed}_e3",
                "selection_status": "fpr_constrained",
                "chosen_threshold": 0.5,
                "val_at_threshold": {"background_fpr": 0.02},
                "test_at_threshold": {
                    "background_fpr": 0.02,
                    "background_samples": 10000,
                    "background_fp_samples": 200,
                    "known_mAP@0.5": 0.45,
                    "event_recall@0.5": 0.55,
                },
            }
            for seed in [7, 42, 99]
        ]
        + [
            {
                "run_tag": "tcn1d-fcos-p2-seed7-jupyter_bg50_ref_s7_e3",
                "selection_status": "fpr_constrained",
                "chosen_threshold": 0.5,
                "val_at_threshold": {"background_fpr": 0.02},
                "test_at_threshold": {
                    "background_fpr": 0.02,
                    "background_samples": 10000,
                    "background_fp_samples": 200,
                    "known_mAP@0.5": 0.5,
                    "event_recall@0.5": 0.6,
                },
            },
            {
                "run_tag": "tcn1d-fcos-p2-seed42-jupyter_bg50_ref_s42_e3",
                "selection_status": "fpr_constrained",
                "chosen_threshold": 0.5,
                "val_at_threshold": {"background_fpr": 0.02},
                "test_at_threshold": {
                    "background_fpr": 0.04,
                    "background_samples": 10000,
                    "background_fp_samples": 400,
                    "known_mAP@0.5": 0.5,
                    "event_recall@0.5": 0.6,
                },
            },
            {
                "run_tag": "tcn1d-fcos-p2-seed99-jupyter_bg50_ref_s99_e3",
                "selection_status": "fpr_constrained",
                "chosen_threshold": 0.5,
                "val_at_threshold": {"background_fpr": 0.02},
                "test_at_threshold": {
                    "background_fpr": 0.06,
                    "background_samples": 10000,
                    "background_fp_samples": 600,
                    "known_mAP@0.5": 0.5,
                    "event_recall@0.5": 0.6,
                },
            },
        ],
    )

    report = summarize(
        tmp_path,
        candidates=["bg50_ref"],
        baseline_candidate="bg20_ref",
        expected_seeds=[7, 42, 99],
        max_background_fpr=0.05,
        min_metric_gain=0.005,
    )

    assert report["status"] == "fail"
    candidate = report["candidates"][0]
    assert candidate["standard"]["background_fpr_max"] == 0.04
    assert candidate["stress"]["background_fpr_max"] == 0.06
    assert "stress_background_fpr_max" in candidate["failed_gates"]


def test_detector_hardbg_gate_promotes_only_complete_candidate(tmp_path):
    _write_json(
        tmp_path / "augmentation_calibration_summary.json",
        {
            "by_target": [
                {
                    "target_fpr": 0.05,
                    "by_candidate": [
                        {
                            "candidate": "bg20_ref_global",
                            "promoted": False,
                            "diagnostics_complete": True,
                            "seeds": [7, 42, 99],
                            "background_fpr_max": 0.04,
                        },
                        {
                            "candidate": "bg50_eventtrain_global",
                            "promoted": True,
                            "diagnostics_complete": True,
                            "seeds": [7, 42, 99],
                            "background_fpr_max": 0.04,
                        }
                    ],
                }
            ]
        },
    )
    _write_json(
        tmp_path / "calibrated_thresholds_detector_hardbg_stress_fpr005.json",
        [
            {
                "run_tag": f"tcn1d-fcos-p2-seed{seed}-jupyter_bg20_ref_s{seed}_e3",
                "selection_status": "fpr_constrained",
                "chosen_threshold": 0.5,
                "val_at_threshold": {"background_fpr": 0.02},
                "test_at_threshold": {
                    "background_fpr": 0.04,
                    "background_samples": 10000,
                    "background_fp_samples": 400,
                    "known_mAP@0.5": 0.49,
                    "event_recall@0.5": 0.59,
                },
            }
            for seed in [7, 42, 99]
        ]
        + [
            {
                "run_tag": f"tcn1d-fcos-p2-seed{seed}-jupyter_bg50_eventtrain_s{seed}_e3",
                "selection_status": "fpr_constrained",
                "chosen_threshold": 0.5,
                "val_at_threshold": {"background_fpr": 0.02},
                "test_at_threshold": {
                    "background_fpr": 0.04,
                    "background_samples": 10000,
                    "background_fp_samples": 400,
                    "known_mAP@0.5": 0.5,
                    "event_recall@0.5": 0.6,
                },
            }
            for seed in [7, 42, 99]
        ],
    )

    report = summarize(
        tmp_path,
        candidates=["bg50_eventtrain"],
        baseline_candidate="bg20_ref",
        expected_seeds=[7, 42, 99],
        max_background_fpr=0.05,
        min_metric_gain=0.005,
    )

    assert report["status"] == "pass"
    assert report["promoted_candidates"] == ["bg50_eventtrain"]
    assert report["candidates"][0]["failed_gates"] == []


def test_detector_hardbg_gate_rejects_stress_metric_regression(tmp_path):
    _write_json(
        tmp_path / "augmentation_calibration_summary.json",
        {
            "by_target": [
                {
                    "target_fpr": 0.05,
                    "by_candidate": [
                        {
                            "candidate": "bg20_ref_global",
                            "promoted": False,
                            "diagnostics_complete": True,
                            "seeds": [7, 42, 99],
                            "background_fpr_max": 0.04,
                        },
                        {
                            "candidate": "bg50_ref_global",
                            "promoted": True,
                            "diagnostics_complete": True,
                            "seeds": [7, 42, 99],
                            "background_fpr_max": 0.04,
                        },
                    ],
                }
            ]
        },
    )
    _write_json(
        tmp_path / "calibrated_thresholds_detector_hardbg_stress_fpr005.json",
        [
            {
                "run_tag": f"tcn1d-fcos-p2-seed{seed}-jupyter_bg20_ref_s{seed}_e3",
                "selection_status": "fpr_constrained",
                "chosen_threshold": 0.5,
                "val_at_threshold": {"background_fpr": 0.02},
                "test_at_threshold": {
                    "background_fpr": 0.04,
                    "background_samples": 10000,
                    "background_fp_samples": 400,
                    "known_mAP@0.5": 0.50,
                    "event_recall@0.5": 0.60,
                },
            }
            for seed in [7, 42, 99]
        ]
        + [
            {
                "run_tag": f"tcn1d-fcos-p2-seed{seed}-jupyter_bg50_ref_s{seed}_e3",
                "selection_status": "fpr_constrained",
                "chosen_threshold": 0.5,
                "val_at_threshold": {"background_fpr": 0.02},
                "test_at_threshold": {
                    "background_fpr": 0.04,
                    "background_samples": 10000,
                    "background_fp_samples": 400,
                    "known_mAP@0.5": 0.501,
                    "event_recall@0.5": 0.601,
                },
            }
            for seed in [7, 42, 99]
        ],
    )

    report = summarize(
        tmp_path,
        candidates=["bg50_ref"],
        baseline_candidate="bg20_ref",
        expected_seeds=[7, 42, 99],
        max_background_fpr=0.05,
        min_metric_gain=0.005,
    )

    assert report["status"] == "fail"
    assert {"stress_map_gain", "stress_recall_gain"}.issubset(set(report["candidates"][0]["failed_gates"]))


def test_detector_hardbg_gate_rejects_point_fpr_with_risky_upper_bound(tmp_path):
    _write_json(
        tmp_path / "augmentation_calibration_summary.json",
        {
            "by_target": [
                {
                    "target_fpr": 0.05,
                    "by_candidate": [
                        {
                            "candidate": "bg20_ref_global",
                            "promoted": False,
                            "diagnostics_complete": True,
                            "seeds": [7, 42, 99],
                            "background_fpr_max": 0.04,
                        },
                        {
                            "candidate": "bg50_ref_global",
                            "promoted": True,
                            "diagnostics_complete": True,
                            "seeds": [7, 42, 99],
                            "background_fpr_max": 0.04,
                        },
                    ],
                }
            ]
        },
    )
    _write_json(
        tmp_path / "calibrated_thresholds_detector_hardbg_stress_fpr005.json",
        [
            {
                "run_tag": f"tcn1d-fcos-p2-seed{seed}-jupyter_bg20_ref_s{seed}_e3",
                "selection_status": "fpr_constrained",
                "chosen_threshold": 0.5,
                "val_at_threshold": {"background_fpr": 0.0},
                "test_at_threshold": {
                    "background_fpr": 0.0,
                    "background_samples": 10000,
                    "background_fp_samples": 0,
                    "known_mAP@0.5": 0.40,
                    "event_recall@0.5": 0.50,
                },
            }
            for seed in [7, 42, 99]
        ]
        + [
            {
                "run_tag": f"tcn1d-fcos-p2-seed{seed}-jupyter_bg50_ref_s{seed}_e3",
                "selection_status": "fpr_constrained",
                "chosen_threshold": 0.5,
                "val_at_threshold": {"background_fpr": 0.0},
                "test_at_threshold": {
                    "background_fpr": 0.0,
                    "background_samples": 30,
                    "background_fp_samples": 0,
                    "known_mAP@0.5": 0.50,
                    "event_recall@0.5": 0.60,
                },
            }
            for seed in [7, 42, 99]
        ],
    )

    report = summarize(
        tmp_path,
        candidates=["bg50_ref"],
        baseline_candidate="bg20_ref",
        expected_seeds=[7, 42, 99],
        max_background_fpr=0.05,
        min_metric_gain=0.005,
    )

    assert report["status"] == "fail"
    assert "stress_background_fpr_wilson95_high_max" in report["candidates"][0]["failed_gates"]
