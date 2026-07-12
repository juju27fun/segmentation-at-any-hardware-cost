import json
from pathlib import Path

from p2.finalization import (
    audit_runs,
    load_calibration_rows,
    parse_variant_seed,
    select_finalists,
    summarize_final_diagnostics,
    wilson_upper,
)


def _run(variant: str, seed: int) -> dict:
    objective = {
        "plain": (0.0, 0.0, "none"),
        "scale_only": (0.1, 0.0, "none"),
        "event_only": (0.0, 0.5, "product"),
        "scale_event": (0.1, 0.5, "product"),
    }[variant]
    suffix = {
        "plain": f"final_obj_plain_s{seed}",
        "scale_only": f"final_obj_scale_only_s{seed}",
        "event_only": f"final_obj_event_only_s{seed}",
        "scale_event": f"final_obj_scale_event_s{seed}",
    }[variant]
    return {
        "run_tag": f"tcn1d-fcos-p2-seed{seed}-{suffix}",
        "dataset": "datasets/interim/segmentation-at-any-hardware-cost/p2_c1_multimodal_dual_clean_jupyter_gain_composition_strong_v1",
        "seed": seed,
        "channels": ["signal"],
        "epochs": 10,
        "background_sample_weight": 2.0,
        "fcos_range_multipliers": "32,48",
        "param_budget": 500000,
        "lambda_scale_ord": objective[0],
        "scale_ord_margin": 0.5,
        "scale_ord_class_weights": [1.0, 1.0, 2.0],
        "event_aux_weight": objective[1],
        "event_aux_score_mode": objective[2],
        "dataset_provenance": {
            "source_dataset": "datasets/processed/particles2snr-f-dual-clean-c1-yolo-4class/v1",
            "augmentation_seed": 42,
            "augmentation_variants_per_sample": 1,
        },
        "dataset_augmentation": {"enabled": True, "train_only": True},
        "best_val_mAP@0.5": 0.4,
        "test_loss": 1.0,
        "test_mAP@0.3": 0.5,
        "test_mAP@0.5": 0.4,
        "test_mAP@0.7": 0.3,
        "test_event_AP@0.5": 0.5,
        "test_background_fp_rate": 0.1,
        "total_training_time_sec": 10.0,
        "history": [
            {"epoch": epoch, "train_loss": 1.0, "val_loss": 1.0, "val_mAP@0.5": 0.4}
            for epoch in range(10)
        ],
    }


def test_parse_variant_seed_accepts_final_and_retained_tags():
    assert parse_variant_seed("tcn1d-fcos-p2-seed7-final_obj_plain_s7") == ("plain", 7)
    assert parse_variant_seed("tcn1d-fcos-p2-seed42-abl_c1_raw_s42") == ("scale_event", 42)


def test_protocol_audit_requires_complete_corrected_matrix(tmp_path: Path):
    runs = tmp_path / "runs"
    runs.mkdir()
    for variant in ("plain", "scale_only", "event_only", "scale_event"):
        for seed in (7, 42, 123):
            run = _run(variant, seed)
            (runs / f"{run['run_tag']}.json").write_text(json.dumps(run), encoding="utf-8")

    report = audit_runs(runs, [7, 42, 123])

    assert report["status"] == "pass"
    assert len(report["cells"]) == 12


def test_protocol_audit_rejects_legacy_source(tmp_path: Path):
    runs = tmp_path / "runs"
    runs.mkdir()
    run = _run("plain", 7)
    run["dataset_provenance"]["source_dataset"] = "particles2snr_f_c1_4class_lim10_trainval"
    (runs / "run.json").write_text(json.dumps(run), encoding="utf-8")

    report = audit_runs(runs, [7], ["plain"])

    assert report["status"] == "fail"
    assert "plain:seed7:source_not_corrected_dual_clean" in report["errors"]


def test_protocol_audit_rejects_legacy_runtime_cache_path(tmp_path: Path):
    runs = tmp_path / "runs"
    runs.mkdir()
    run = _run("plain", 7)
    run["dataset"] = "P2/data/p2_c1_multimodal_dual_clean_jupyter_gain_composition_strong_v1"
    (runs / "run.json").write_text(json.dumps(run), encoding="utf-8")

    report = audit_runs(runs, [7], ["plain"])

    assert "plain:seed7:dataset_not_canonical_corrected_cache" in report["errors"]


def test_protocol_audit_rejects_non_finite_training_evidence(tmp_path: Path):
    runs = tmp_path / "runs"
    runs.mkdir()
    run = _run("plain", 7)
    run["history"][4]["val_loss"] = float("nan")
    (runs / "run.json").write_text(json.dumps(run), encoding="utf-8")

    report = audit_runs(runs, [7], ["plain"])

    assert report["status"] == "fail"
    assert any("non_finite_numeric_evidence" in error for error in report["errors"])


def _calibration_row(variant: str, seed: int, map50: float, recall: float, fp: int = 3, total: int = 730) -> dict:
    run = _run(variant, seed)
    return {
        "run_tag": run["run_tag"],
        "max_background_fpr": 0.10,
        "selection_status": "fpr_constrained",
        "chosen_threshold": 0.5,
        "test_at_threshold": {
            "known_mAP@0.5": map50,
            "event_AP@0.5": recall - 0.02,
            "event_recall@0.5": recall,
            "background_fpr": fp / total,
            "background_fp_samples": fp,
            "background_samples": total,
        },
    }


def test_selection_prefers_simpler_equivalent_candidate(tmp_path: Path):
    reports = []
    values = {"plain": (0.50, 0.60), "scale_only": (0.515, 0.625), "event_only": (0.48, 0.64), "scale_event": (0.52, 0.62)}
    for variant, (map50, recall) in values.items():
        for seed in (7, 42, 123):
            reports.append(_calibration_row(variant, seed, map50, recall))
    path = tmp_path / "calibration.json"
    path.write_text(json.dumps(reports), encoding="utf-8")
    rows = load_calibration_rows(path, 0.10)

    report = select_finalists(rows, rows, [7, 42, 123])

    assert report["status"] == "pass"
    assert report["selected_variant"] == "scale_only"
    assert report["comparator_variant"] == "plain"
    assert len(report["paired_effects"]) == 5
    scale_effect = next(effect for effect in report["paired_effects"] if effect["effect"] == "scale_without_event")
    assert scale_effect["known_mAP@0.5"]["n"] == 3
    assert scale_effect["known_mAP@0.5"]["ci95_half"] < 1e-12
    assert scale_effect["known_mAP@0.5"]["same_direction"] is True


def test_selection_rejects_candidate_with_risky_wilson_bound(tmp_path: Path):
    reports = []
    for variant in ("plain", "scale_only", "event_only", "scale_event"):
        for seed in (7, 42, 123):
            fp = 70 if variant == "scale_event" and seed == 123 else 3
            reports.append(_calibration_row(variant, seed, 0.60 if variant == "scale_event" else 0.50, 0.65, fp=fp))
    path = tmp_path / "calibration.json"
    path.write_text(json.dumps(reports), encoding="utf-8")
    rows = load_calibration_rows(path, 0.10)

    report = select_finalists(rows, rows, [7, 42, 123])

    scale_event = next(row for row in report["candidates"] if row["variant"] == "scale_event")
    assert scale_event["eligible"] is False
    assert "stress_wilson95_seed123" in scale_event["failures"]
    assert report["selected_variant"] != "scale_event"


def test_selection_rejects_stress_report_with_retuned_threshold(tmp_path: Path):
    reports = []
    for variant in ("plain", "scale_only", "event_only", "scale_event"):
        for seed in (7, 42, 123):
            reports.append(_calibration_row(variant, seed, 0.50, 0.65))
    standard_path = tmp_path / "standard.json"
    stress_path = tmp_path / "stress.json"
    standard_path.write_text(json.dumps(reports), encoding="utf-8")
    stress_reports = json.loads(json.dumps(reports))
    next(
        row
        for row in stress_reports
        if "final_obj_scale_event_s123" in row["run_tag"]
    )["chosen_threshold"] = 0.6
    stress_path.write_text(json.dumps(stress_reports), encoding="utf-8")

    report = select_finalists(
        load_calibration_rows(standard_path, 0.10),
        load_calibration_rows(stress_path, 0.10),
        [7, 42, 123],
    )

    scale_event = next(row for row in report["candidates"] if row["variant"] == "scale_event")
    assert "standard_stress_threshold_mismatch_seed123" in scale_event["failures"]
    assert scale_event["eligible"] is False


def test_selection_rejects_candidate_with_class_collapse(tmp_path: Path):
    reports = []
    for variant in ("plain", "scale_only", "event_only", "scale_event"):
        for seed in (7, 42, 123):
            reports.append(_calibration_row(variant, seed, 0.60 if variant == "scale_event" else 0.50, 0.65))
    path = tmp_path / "calibration.json"
    path.write_text(json.dumps(reports), encoding="utf-8")
    rows = load_calibration_rows(path, 0.10)
    diagnostics = {
        "aggregates": [
            {
                "variant": variant,
                "seeds": [7, 42, 123],
                "class_collapse": variant == "scale_event",
            }
            for variant in ("plain", "scale_only", "event_only", "scale_event")
        ]
    }

    report = select_finalists(rows, rows, [7, 42, 123], diagnostics=diagnostics)

    scale_event = next(row for row in report["candidates"] if row["variant"] == "scale_event")
    assert scale_event["eligible"] is False
    assert "class_collapse" in scale_event["failures"]
    assert report["selected_variant"] != "scale_event"


def test_selection_uses_simplest_bounded_fallback_when_every_class_collapses(tmp_path: Path):
    reports = []
    for variant in ("plain", "scale_only", "event_only", "scale_event"):
        for seed in (7, 42, 123):
            reports.append(_calibration_row(variant, seed, 0.60 if variant == "scale_event" else 0.50, 0.65))
    path = tmp_path / "calibration.json"
    path.write_text(json.dumps(reports), encoding="utf-8")
    rows = load_calibration_rows(path, 0.10)
    diagnostics = {
        "aggregates": [
            {"variant": variant, "seeds": [7, 42, 123], "class_collapse": True}
            for variant in ("plain", "scale_only", "event_only", "scale_event")
        ]
    }

    report = select_finalists(rows, rows, [7, 42, 123], diagnostics=diagnostics)

    assert report["status"] == "bounded"
    assert report["selected_variant"] == "plain"
    assert report["comparator_variant"] == "scale_event"
    assert report["claim_disposition"] == "bounded_rejection_or_limitation"


def test_confirmation_selection_supports_exactly_two_finalists(tmp_path: Path):
    reports = []
    for variant, map50 in (("plain", 0.50), ("scale_event", 0.55)):
        for seed in (7, 11, 42, 99, 123):
            reports.append(_calibration_row(variant, seed, map50, 0.65))
    path = tmp_path / "calibration.json"
    path.write_text(json.dumps(reports), encoding="utf-8")
    rows = load_calibration_rows(path, 0.10)
    diagnostics = {
        "aggregates": [
            {"variant": variant, "seeds": [7, 11, 42, 99, 123], "class_collapse": False}
            for variant in ("plain", "scale_event")
        ]
    }

    report = select_finalists(rows, rows, [7, 11, 42, 99, 123], diagnostics=diagnostics)

    assert report["status"] == "pass"
    assert {candidate["variant"] for candidate in report["candidates"]} == {"plain", "scale_event"}
    assert report["paired_effects"] == []
    assert report["selected_variant"] == "scale_event"
    assert report["comparator_variant"] == "plain"


def test_wilson_upper_is_above_point_estimate():
    assert wilson_upper(3, 730) > 3 / 730


def test_final_diagnostics_aggregate_all_frozen_cells(tmp_path: Path):
    diagnostics = tmp_path / "diagnostics"
    diagnostics.mkdir()
    for variant in ("plain", "scale_only"):
        for seed in (7, 42):
            run_tag = _run(variant, seed)["run_tag"]
            report = {
                "run_tag": f"{run_tag}_final_fpr010",
                "threshold": 0.4,
                "threshold_metrics": {
                    "known_mAP@0.5": 0.5,
                    "event_AP@0.5": 0.6,
                    "event_recall@0.5": 0.7,
                    "background_fpr": 0.04,
                },
                "pr_curves": {"0": {"ap": 0.4}, "1": {"ap": 0.5}, "2": {"ap": 0.6}},
                "tide": {"counts": {"cls": 4, "loc": 3, "missed": 2}},
                "event_tide": {"counts": {"missed": 1}},
                "scale_metrics": {
                    "by_duration": {"bins": [{"label": "very_long", "mAP@0.5": 0.2}]}
                },
                "dominant_failure": {"label": "class_confusion"},
            }
            path = diagnostics / f"diagnostics_{run_tag}_final_fpr010_test.json"
            path.write_text(json.dumps(report), encoding="utf-8")

    summary = summarize_final_diagnostics(
        diagnostics,
        expected_variants=["plain", "scale_only"],
        expected_seeds=[7, 42],
    )

    assert summary["status"] == "pass"
    assert summary["missing_cells"] == []
    assert summary["aggregates"][0]["ap_2um"]["mean"] == 0.4
    assert summary["aggregates"][0]["event_missed"]["mean"] == 1.0
    assert summary["aggregates"][0]["class_collapse"] is False


def test_final_diagnostics_do_not_average_away_one_seed_class_collapse(tmp_path: Path):
    diagnostics = tmp_path / "diagnostics"
    diagnostics.mkdir()
    for seed, ap_2um in ((7, 0.0), (42, 0.50), (123, 0.50)):
        run_tag = _run("plain", seed)["run_tag"]
        report = {
            "run_tag": f"{run_tag}_final_fpr010",
            "threshold_metrics": {
                "known_mAP@0.5": 0.4,
                "event_AP@0.5": 0.5,
                "event_recall@0.5": 0.6,
                "background_fpr": 0.05,
            },
            "pr_curves": {"0": {"ap": ap_2um}, "1": {"ap": 0.4}, "2": {"ap": 0.4}},
            "tide": {"counts": {}},
            "event_tide": {"counts": {}},
            "scale_metrics": {"by_duration": {"bins": []}},
        }
        path = diagnostics / f"diagnostics_{run_tag}_final_fpr010_test.json"
        path.write_text(json.dumps(report), encoding="utf-8")

    summary = summarize_final_diagnostics(diagnostics, ["plain"], [7, 42, 123])

    aggregate = summary["aggregates"][0]
    assert aggregate["ap_2um"]["mean"] > 0.01
    assert aggregate["class_collapse"] is True
    assert aggregate["class_collapse_cells"] == [{"seed": 7, "class": "2um", "ap": 0.0}]
    assert aggregate["minimum_cell_class_ap"] == 0.0
