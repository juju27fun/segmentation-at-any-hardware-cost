from __future__ import annotations

import json
from pathlib import Path

from p2.class_collapse_reporting import (
    build_background_report,
    build_root_cause_report,
    select_representative_examples,
)


def _event(run: str, variant: str, seed: int, class_name: str, category: str, index: int) -> dict:
    return {
        "run_tag": run,
        "variant": variant,
        "seed": str(seed),
        "class_name": class_name,
        "error_category": category,
        "raw_score_category": category,
        "event_detected_iou050": str(category in {"matched_correct_class_iou050", "matched_wrong_class_iou050"}),
        "correct_class_detected_iou050": str(category == "matched_correct_class_iou050"),
        "sample_id": f"sample-{index}",
    }


def test_representative_selection_is_deterministic_and_bounded() -> None:
    rows = []
    for index in range(20):
        rows.append(_event(f"run-{index % 6}", "plain", 7, "2um", "matched_correct_class_iou050", index))
    first = select_representative_examples(rows, [])
    second = select_representative_examples(rows, [])
    assert [row["selection_key"] for row in first] == [row["selection_key"] for row in second]
    assert len(first) == 5
    assert len({row["run_tag"] for row in first}) == 5


def test_background_report_rejects_overlapping_external_population() -> None:
    rows = []
    for population, count in (("standard", 425), ("external", 305)):
        for index in range(count):
            rows.append(
                {
                    "run_tag": "tcn1d-fcos-p2-seed7-final_obj_plain_s7",
                    "variant": "plain",
                    "seed": "7",
                    "population": population,
                    "background_category": "noise",
                    "false_positive": str(index < 10),
                    "max_score": "0.2",
                    "frozen_threshold": "0.5",
                }
            )
    report = build_background_report(rows)
    assert report["status"] == "fail"  # Complete matrix requires 12 runs.
    assert report["by_run"][0]["background_samples"] == 730
    assert report["by_run"][0]["false_positive_samples"] == 20
    assert report["errors"]
    assert "external=305" in report["errors"][0]


def test_root_cause_fails_closed_on_incomplete_counts(tmp_path: Path) -> None:
    diagnostics = tmp_path / "diagnostics"
    diagnostics.mkdir()
    run = "tcn1d-fcos-p2-seed7-final_obj_plain_s7"
    (diagnostics / "diagnostics_fixture_test.json").write_text(
        json.dumps({"run_tag": run + "_final_fpr010", "pr_curves": {"0": {"ap": 0.0}, "1": {"ap": 0.2}, "2": {"ap": 0.3}}})
    )
    report = build_root_cause_report([_event(run, "plain", 7, "2um", "no_prediction", 0)], diagnostics)
    assert report["status"] == "fail"
    assert report["zero_ap_cells"][0]["dominant_mechanism"] == "no_prediction"
