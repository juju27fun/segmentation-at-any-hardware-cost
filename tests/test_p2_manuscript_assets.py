from __future__ import annotations

import csv
import json
from pathlib import Path

from p2.manuscript_assets import CAPTIONS, VARIANT_LABELS, build_manuscript_assets, graphviz_sources


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_publication_labels_do_not_expose_internal_variant_names() -> None:
    assert VARIANT_LABELS["scale_only"] == "Scale ordinal"
    assert VARIANT_LABELS["event_only"] == "Event presence"
    assert all("_" not in label for label in VARIANT_LABELS.values())


def test_schema_sources_capture_final_data_and_event_head_paths() -> None:
    sources = graphviz_sources()
    assert len(sources) == 3
    data = sources["schema_01_data_and_representation"]
    model = sources["schema_02_model_architecture"]
    decision = sources["schema_03_experiment_and_decision_loop"]
    assert "gain + offset/drift + composition" in data
    assert "normalized raw channel only" in data
    assert "class logits + centerness" in model
    assert "event variants" in model
    assert "425 canonical background rows" in decision
    assert "402-content-disjoint sensitivity" in decision
    assert "0 checkpoints rescued" in decision


def test_captions_state_units_and_diagnostic_boundaries() -> None:
    assert "one standard deviation" in CAPTIONS["figure_01_representation_tradeoff"]
    assert "ground-truth/checkpoint rows" in CAPTIONS["figure_05_root_cause"]
    assert "not localization-aware" in CAPTIONS["figure_s01_event_head_auroc"]


def test_complete_report_corrects_reviewed_caption_and_method_errors() -> None:
    report = Path(__file__).resolve().parents[1] / "docs/P2_COMPLETE_STUDY_REPORT.md"
    text = report.read_text(encoding="utf-8")
    assert "all 305 rows previously described as external were the same noise pool" in text
    assert "only 4/12" in text
    assert "402 content-unique backgrounds" in text
    assert "Each point represents a frozen checkpoint" not in text
    assert "canonical cache nevertheless retained train-only" in text
    assert "PARTICLE_DETECTION_PIPELINE_COMPARISON.md" in text
    assert "comparison is still running" not in text
    assert "benchmark evidence, not selected P2 candidates" in text
    assert "All twelve cells passed" not in text
    assert "over 201 event-containing test samples and 730 backgrounds" not in text


def test_build_manuscript_assets_from_canonical_shaped_tables(tmp_path: Path) -> None:
    freeze = tmp_path / "freeze"
    tables = freeze / "paper/tables"
    candidates = []
    class_rows = []
    background_rows = []
    for variant_index, variant in enumerate(("plain", "scale_only", "event_only", "scale_event")):
        candidates.append(
            {
                "variant": variant,
                "eligible": False,
                "mean_mAP@0.5": 0.30 - variant_index * 0.01,
                "mAP_ci95_half": 0.10,
                "mean_event_recall@0.5": 0.60 + variant_index * 0.01,
                "stress_fpr_max": 0.05,
                "stress_wilson95_max": 0.07,
                "failures": "class_collapse",
            }
        )
        for seed_index, seed in enumerate((7, 42, 123)):
            for class_index, class_name in enumerate(("2um", "4um", "10um")):
                class_rows.append(
                    {
                        "run_tag": f"{variant}-{seed}",
                        "variant": variant,
                        "seed": seed,
                        "class_name": class_name,
                        "ap_at_050": 0.0 if class_name == "2um" else 0.2 + class_index * 0.2 + seed_index * 0.01,
                    }
                )
            background_rows.append(
                {
                    "run_tag": f"{variant}-{seed}",
                    "variant": variant,
                    "seed": seed,
                    "threshold": 0.4,
                "canonical_test_rows": 425,
                "canonical_false_positive_rows": 30,
                "canonical_point_fpr": 0.071,
                "canonical_wilson95_high": 0.099,
                "strict_unique_backgrounds": 402,
                "strict_false_positive_backgrounds": 30,
                "strict_point_fpr": 0.075,
                "strict_wilson95_high": 0.104,
                }
            )
    effects = [
        {
            "effect": effect,
            "metric": "known_mAP@0.5",
            "mean": 0.0,
            "ci95_half": 0.1,
            "same_direction": False,
        }
        for effect in ("scale_without_event", "event_without_scale", "scale_with_event", "event_with_scale", "interaction")
    ]
    _write_csv(tables / "03_candidate_quality_fpr_uncertainty.csv", candidates)
    _write_csv(tables / "04_objective_factorial_map_effects.csv", effects)
    _write_csv(tables / "05_per_class_ap_collapse.csv", class_rows)
    _write_csv(tables / "08_background_control.csv", background_rows)
    _write_csv(
        tables / "09_representation_quality_latency.csv",
        [
            {"variant": "ablation_raw", "online_ms": 15.0, "mAP_mean": 0.26, "mAP_std": 0.03},
            {"variant": "ablation_raw_hilbert_stft", "online_ms": 17.0, "mAP_mean": 0.265, "mAP_std": 0.02},
        ],
    )
    coverage = [
        {
            "class_name": name,
            "n_gt": n,
            "correct_class_candidate_coverage_at_001": low,
            "correct_class_candidate_coverage_frozen": frozen_value,
        }
        for name, n, low, frozen_value in (
            ("2um", 720, 0.90, 0.0),
            ("4um", 3348, 0.97, 0.82),
            ("10um", 528, 0.92, 0.29),
            ("all", 4596, 0.96, 0.63),
        )
    ]
    _write_csv(freeze / "final_analysis/candidate_coverage.csv", coverage)
    _write_csv(
        freeze / "final_analysis/event_head_summary.csv",
        [
            {
                "run_tag": f"{variant}-{seed}",
                "variant": variant,
                "seed": seed,
                "positive_samples": 208,
                "background_samples": 425,
                "strict_background_samples": 402,
                "event_head_sample_auroc": 0.90,
                "strict_event_head_sample_auroc": 0.89,
            }
            for variant in ("event_only", "scale_event")
            for seed in (7, 42, 123)
        ],
    )
    _write_csv(
        freeze / "class_collapse/collapse_event_rows.csv",
        [
            {"class_name": class_name, "error_category": category}
            for class_name in ("2um", "4um", "10um")
            for category in (
                "below_threshold_correct_candidate",
                "matched_wrong_class_iou050",
                "localized_iou010_to_050",
                "no_prediction",
            )
        ],
    )

    output = tmp_path / "output"
    manifest = build_manuscript_assets(freeze, output, render_graphviz=False)
    assert manifest["figure_count"] == 6
    assert manifest["schema_count"] == 3
    assert (output / "figures/figure_05_root_cause.svg").is_file()
    assert (output / "schemas/schema_02_model_architecture.dot").is_file()
    run = json.loads((output / "run.json").read_text(encoding="utf-8"))
    assert run["scope"].startswith("P2-only")
    for required in ("run_id", "project", "dataset", "command", "created_at", "repositories"):
        assert required in run
