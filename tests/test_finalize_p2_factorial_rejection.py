import json
from pathlib import Path

from scripts.summarization.finalize_p2_factorial_rejection import build, finalize_manifest, write


def _dump(path: Path, payload: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_builds_definitive_rejection_without_selecting_candidate(tmp_path: Path):
    factorial = tmp_path / "factorial"
    candidates = []
    for variant in ("plain", "scale_only", "event_only", "scale_event"):
        candidates.append(
            {
                "variant": variant,
                "eligible": False,
                "failures": ["class_collapse", "stress_wilson95_seed42"],
                "standard": {
                    "known_mAP@0.5": {"mean": 0.25, "ci95_half": 0.10},
                    "event_recall@0.5": {"mean": 0.60},
                },
                "stress_background_fpr_max": 0.08,
                "stress_wilson95_max": 0.11,
            }
        )
    _dump(
        factorial / "final_objective_selection.json",
        {
            "status": "fail",
            "selected_variant": None,
            "selection_reason": "no_eligible_candidate",
            "candidates": candidates,
            "paired_effects": [
                {
                    "effect": effect,
                    **{
                        metric: {"mean": 0.0, "ci95_half": 0.1, "same_direction": False}
                        for metric in ("known_mAP@0.5", "event_AP@0.5", "event_recall@0.5", "background_fpr")
                    },
                }
                for effect in ("scale_without_event", "event_without_scale", "scale_with_event", "event_with_scale", "interaction")
            ],
        },
    )
    _dump(
        factorial / "final_diagnostics_summary.json",
        {
            "status": "pass",
            "aggregates": [
                {
                    "variant": variant,
                    "ap_2um": {"mean": 0.0},
                    "ap_4um": {"mean": 0.2},
                    "ap_10um": {"mean": 0.1},
                    "minimum_cell_class_ap": 0.0,
                    "class_collapse_cells": [{"seed": 7, "class": "2um", "ap": 0.0}],
                }
                for variant in ("plain", "scale_only", "event_only", "scale_event")
            ],
        },
    )
    paper = _dump(
        tmp_path / "paper.json",
        {
            "rows": [
                {"pipeline": "P2", "variant": "ablation_raw", "target_fpr": 0.10, "mAP_mean": 0.26, "event_recall_mean": 0.68, "online_ms": 15.0},
                {"pipeline": "P2", "variant": "ablation_raw_hilbert_stft", "target_fpr": 0.10, "mAP_mean": 0.265, "event_recall_mean": 0.69, "online_ms": 17.0},
            ]
        },
    )
    provenance = _dump(
        tmp_path / "provenance.json",
        {"status": "pass", "source_label_rows_checked": 2888, "source_label_rows_matched": 2888},
    )

    report = build(factorial, paper, provenance)
    write(report, factorial / "final_analysis")

    assert report["disposition"] == "reject_no_eligible_candidate_at_gate2"
    assert report["confirmation_status"] == "not_authorized_by_gate2"
    assert "none of the four" in report["supported_claim"]
    assert (factorial / "final_analysis" / "FINAL_DECISION.md").is_file()
    assert (factorial / "final_analysis" / "factorial_candidate_failures.csv").is_file()
    assert (factorial / "final_analysis" / "objective_factorial_effects.csv").is_file()
    assert (factorial / "final_analysis" / "figures" / "stress_fpr_wilson_failures.png").is_file()


def test_finalize_manifest_preserves_original_status_across_reruns():
    manifest = {"status": "failed_selection"}

    finalize_manifest(manifest, "reject_no_eligible_candidate_at_gate2")
    finalize_manifest(manifest, "reject_no_eligible_candidate_at_gate2")

    assert manifest["status"] == "complete"
    assert manifest["selection_execution_status"] == "failed_selection"
    assert manifest["study_outcome"] == "reject_no_eligible_candidate_at_gate2"
    assert manifest["final_decision"] == "final_analysis/final_decision.json"
